import sys
import os
import subprocess
import time
import urllib.request
import zipfile
import shutil
from pathlib import Path
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication


# Path setup so that "wsi_align_and_analyse" can be imported from src/ or project root
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

# Constants
REPO_URL_TEMPLATE = "https://{token}@github.com/burlakabogdan/wsi_align_and_analyse.git"
MINGIT_URL = "https://github.com/git-for-windows/git/releases/download/v2.43.0.windows.1/MinGit-2.43.0-64-bit.zip"
MINGIT_DIR = Path(".bin") / "git"
MINGIT_EXE = MINGIT_DIR / "cmd" / "git.exe"

# Test mode: Set to True to force MinGit download even if system Git exists
FORCE_MINGIT_DOWNLOAD = False



def run_command(command, cwd=None, check=False):
    """Run a shell command and print output."""
    import re
    cmd_str = ' '.join(str(c) for c in command)
    # Mask token: https://TOKEN@github.com -> https://***@github.com
    display_str = re.sub(r'(https://)[^@]+(@)', r'\1***\2', cmd_str)
    print(f"Running: {display_str}")
    try:
        result = subprocess.run(
            command, 
            cwd=cwd, 
            check=check, 
            text=True, 
            capture_output=True
        )
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("Stderr:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"Error running command: {e}")
        return False

def get_git_command():
    """Find a usable git command. Returns path to git executable or 'git'."""
    # Test mode: Force MinGit download
    if FORCE_MINGIT_DOWNLOAD:
        print("[TEST MODE] Forcing MinGit download...")
        return None
    
    # 1. Check for local Portable Git
    if MINGIT_EXE.exists():
        return str(MINGIT_EXE)
    
    # 2. Check system Git
    try:
        subprocess.run(["git", "--version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "git"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

def download_and_install_mingit():
    """Download and extract MinGit."""
    # Check if already downloaded
    if MINGIT_EXE.exists():
        print("Portable Git already installed. Skipping download.")
        return True
    
    print("Git not found. Downloading Portable Git (MinGit)...")
    try:
        MINGIT_DIR.mkdir(parents=True, exist_ok=True)
        zip_path = MINGIT_DIR / "mingit.zip"
        
        # Download
        print(f"Downloading from {MINGIT_URL}...")
        with urllib.request.urlopen(MINGIT_URL) as response, open(zip_path, 'wb') as out_file:
            shutil.copyfileobj(response, out_file)
            
        # Extract
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(MINGIT_DIR)
            
        # Cleanup
        zip_path.unlink()
        print("Portable Git installed successfully.")
        return True
    except Exception as e:
        print(f"Failed to install Portable Git: {e}")
        return False

def setup_git_repository(git_cmd, remote_url=None):
    """Initialize Git repository and configure remote if needed."""
    from PyQt6.QtWidgets import QMessageBox
    
    # Check if .git directory exists
    if os.path.isdir(".git"):
        print("Git repository already initialized.")
        return True
    
    print("Git repository not found.")
    
    # If no token/remote_url, skip setup to avoid authentication prompts
    if not remote_url:
        print("No GitHub token configured. Skipping Git repository setup.")
        print("To enable automatic updates:")
        print("  1. Open application settings")
        print("  2. Add your GitHub Personal Access Token")
        print("  3. Restart the application")
        return False
    
    # Ask user if they want to initialize
    msg = QMessageBox()
    msg.setWindowTitle("Git Repository Setup")
    msg.setText("This directory is not a Git repository.")
    msg.setInformativeText(
        "Do you want to initialize it and connect to the remote repository?\n\n"
        "This will allow automatic updates from GitHub."
    )
    msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    msg.setDefaultButton(QMessageBox.StandardButton.Yes)
    
    ret = msg.exec()
    
    if ret != QMessageBox.StandardButton.Yes:
        print("Git setup skipped by user.")
        return False
    
    try:
        # Initialize repository
        print("Initializing Git repository...")
        if not run_command([git_cmd, "init"]):
            print("Failed to initialize Git repository.")
            return False
        
        # Configure remote
        repo_url = "https://github.com/burlakabogdan/wsi_align_and_analyse.git"
        if remote_url:
            repo_url = remote_url
        
        # Mask token in output
        display_url = repo_url
        if '@' in repo_url:
            # Extract token part and mask it
            parts = repo_url.split('@')
            token_part = parts[0].split('//')[-1]
            display_url = repo_url.replace(token_part + '@', '***@')
        
        print(f"Adding remote 'origin': {display_url}")
        if not run_command([git_cmd, "remote", "add", "origin", repo_url]):
            print("Failed to add remote.")
            return False
        
        # Fetch from remote
        print("Fetching from remote...")
        if not run_command([git_cmd, "fetch", "origin"]):
            print("Failed to fetch from remote.")
            return False
        
        # Ask user which branch/tag to checkout
        from PyQt6.QtCore import QSettings
        settings = QSettings()
        dev_mode = settings.value("dev_mode", False, type=bool)
        
        if dev_mode:
            # Development mode: checkout master
            print("Development mode: checking out master branch...")
            target = "master"
            checkout_cmd = [git_cmd, "checkout", "-b", "master", "origin/master"]
        else:
            # User mode: checkout latest tag
            print("User mode: checking out latest release tag...")
            
            # Get latest tag
            latest_tag_proc = subprocess.run(
                [git_cmd, "tag", "--sort=-version:refname"],
                capture_output=True, text=True
            )
            
            if latest_tag_proc.returncode == 0 and latest_tag_proc.stdout.strip():
                target = latest_tag_proc.stdout.strip().split('\n')[0]
                checkout_cmd = [git_cmd, "checkout", target]
            else:
                print("No tags found. Checking out master branch...")
                target = "master"
                checkout_cmd = [git_cmd, "checkout", "-b", "master", "origin/master"]
        
        print(f"Checking out {target}...")
        if not run_command(checkout_cmd):
            print(f"Failed to checkout {target}.")
            return False
        
        print("Git repository setup completed successfully!")
        
        # Show success message
        success_msg = QMessageBox()
        success_msg.setIcon(QMessageBox.Icon.Information)
        success_msg.setWindowTitle("Git Setup Complete")
        success_msg.setText("Git repository has been initialized successfully!")
        success_msg.setInformativeText(
            f"Repository is now connected to GitHub.\n"
            f"Current version: {target}\n\n"
            f"The application will now install dependencies and start."
        )
        success_msg.exec()
        
        return True
        
    except Exception as e:
        print(f"Error during Git setup: {e}")
        
        error_msg = QMessageBox()
        error_msg.setIcon(QMessageBox.Icon.Critical)
        error_msg.setWindowTitle("Git Setup Failed")
        error_msg.setText("Failed to initialize Git repository.")
        error_msg.setInformativeText(f"Error: {str(e)}")
        error_msg.exec()
        
        return False

def update_remote_url(git_cmd, remote_url, dev_mode=False):
    """Update the remote URL to use authentication token."""
    if dev_mode:
        print("Dev Mode: Skipping remote URL update to preserve developer credentials.")
        return True

    if not remote_url:
        return True  # No token, skip update
    
    try:
        # Check if remote exists
        result = subprocess.run(
            [git_cmd, "remote", "get-url", "origin"],
            capture_output=True, text=True
        )
        
        if result.returncode == 0:
            current_url = result.stdout.strip()
            
            # Always update if we have a token-based URL (contains @)
            # This ensures authentication works even if URL looks the same
            if '@' in remote_url:
                if not run_command([git_cmd, "remote", "set-url", "origin", remote_url]):
                    print("Warning: Failed to update remote URL.")
                    return False
            elif current_url != remote_url:
                if not run_command([git_cmd, "remote", "set-url", "origin", remote_url]):
                    print("Warning: Failed to update remote URL.")
                    return False
        else:
            print("Warning: Could not get current remote URL.")
        
        return True
    except Exception as e:
        print(f"Warning: Could not update remote URL: {e}")
        return True  # Don't fail, just warn


def main():
    print("--------------------------------------------------")
    print("WSI Align & Analyse - Launcher & Updater")
    print("--------------------------------------------------")

    # 1. Initialize Qt Core to access QSettings
    # 1. Initialize Qt Application to access QSettings and show Dialogs
    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setOrganizationName("WSIAlignAndAnalyse")
    app.setApplicationName("AppSettings")
    
    settings = QSettings()
    token = settings.value("github_token", "")
    
    # Clean up token if user accidentally saved full URL
    if token:
        original_token = token
        token_modified = False
        
        # Check if token is suspiciously long (normal tokens are ~93-107 chars)
        if len(token) > 120:
            print("WARNING: Token is unusually long. Checking for duplication...")
            
            # Check if token appears to be duplicated
            if token.startswith('github_pat_'):
                # Try to find where the duplication starts
                # Normal fine-grained token is ~93 chars
                expected_length = 93
                if len(token) >= expected_length * 2:
                    first_part = token[:expected_length]
                    # Check if it's duplicated
                    if token.startswith(first_part + 'github_pat_'):
                        print("         Detected duplicated token. Extracting first occurrence...")
                        token = first_part
                        token_modified = True
            elif token.startswith('ghp_'):
                # Classic tokens are ~40 chars
                expected_length = 40
                if len(token) >= expected_length * 2:
                    first_part = token[:expected_length]
                    if token.startswith(first_part + 'ghp_'):
                        print("         Detected duplicated token. Extracting first occurrence...")
                        token = first_part
                        token_modified = True
        
        # If token contains 'github.com', extract just the token part
        if 'github.com' in token or '@' in token or 'https://' in token:
            print("WARNING: It looks like you saved a full URL instead of just the token.")
            print("         Attempting to extract the token...")
            
            # Try to extract token from URL format: https://TOKEN@github.com/...
            if '@github.com' in token:
                # Extract part between https:// and @github.com
                token = token.split('https://')[-1].split('@github.com')[0]
                print(f"         Extracted token (starts with: {token[:10]}...)")
                token_modified = True
            else:
                print("         ERROR: Could not extract token from the saved value.")
                print("         Please save only the token (e.g., ghp_... or github_pat_...)")
                token = ""
        
        # Save cleaned token if it was modified
        if token_modified and token:
            print(f"         Cleaned token length: {len(token)} characters")
            settings.setValue("github_token", token)
            print("         Cleaned token saved to settings.")
    
    # Validate token format
    if token:
        # GitHub tokens should start with 'ghp_' (classic) or 'github_pat_' (fine-grained)
        if not (token.startswith('ghp_') or token.startswith('github_pat_')):
            print("WARNING: The GitHub token doesn't look like a valid Personal Access Token.")
            print("         Classic tokens start with 'ghp_', fine-grained tokens start with 'github_pat_'")
            print("         If you entered your GitHub password, please create a Personal Access Token instead.")
            print("         See: https://github.com/settings/tokens")

    # 2. Ensure Git is available
    git_cmd = get_git_command()
    if not git_cmd:
        if download_and_install_mingit():
            git_cmd = str(MINGIT_EXE)
        else:
            print("WARNING: Git not found and could not be installed. Update skipped.")
            git_cmd = None

    # 3. Prepare Git URL
    if token:
        print("GitHub token found in settings. Using authenticated update.")
        remote_url = REPO_URL_TEMPLATE.format(token=token)
    else:
        print("No GitHub token found in settings. Trying standard update (public/ssh)...")
        remote_url = None

    # 4. Perform Update
    if git_cmd:
        if not os.path.isdir(".git"):
            print("Not a git repository.")
            # Try to set up Git repository
            if setup_git_repository(git_cmd, remote_url):
                print("Git repository initialized. Continuing with update check...")
                # After successful setup, install dependencies and run migrations
                print("Installing dependencies...")
                run_command([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
                print("Checking database migrations...")
                run_command(["alembic", "upgrade", "head"])
            else:
                print("Skipping update - Git repository not configured.")
        else:
            # Git repository exists, proceed with update check
            print("Checking for updates...")
            
            # Determine mode
            dev_mode = settings.value("dev_mode", False, type=bool)
            
            # Update remote URL with token if available (and not in Dev Mode)
            update_remote_url(git_cmd, remote_url, dev_mode)
            
            if dev_mode:
                # Development mode: check master branch
                target_branch = "master"
                print(f"Update Mode: Development (Target: {target_branch})")
                
                # Fetch latest changes
                fetch_cmd = [git_cmd, "fetch", "origin", target_branch]
                if run_command(fetch_cmd):
                    # Get current hash
                    current_hash_proc = subprocess.run([git_cmd, "rev-parse", "HEAD"], capture_output=True, text=True)
                    current_hash = current_hash_proc.stdout.strip()
                    
                    # Get target hash
                    target_hash_proc = subprocess.run([git_cmd, "rev-parse", f"origin/{target_branch}"], capture_output=True, text=True)
                    target_hash = target_hash_proc.stdout.strip()
                    
                    if current_hash != target_hash:
                        print(f"New version available ({target_hash[:7]}).")
                        
                        # Get version description (last commit message)
                        log_proc = subprocess.run(
                            [git_cmd, "log", "-1", "--pretty=%B", f"origin/{target_branch}"], 
                            capture_output=True, text=True, encoding='utf-8', errors='replace'
                        )
                        version_desc = log_proc.stdout.strip()
                        
                        # Show Dialog
                        from PyQt6.QtWidgets import QMessageBox
                        
                        msg = QMessageBox()
                        msg.setWindowTitle("Update Available")
                        msg.setText(f"A new version is available (Dev).")
                        msg.setInformativeText(f"Branch: {target_branch}\n\nVersion Info:\n{version_desc}\n\nDo you want to update?")
                        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                        msg.setDefaultButton(QMessageBox.StandardButton.Yes)
                        
                        ret = msg.exec()
                        
                        if ret == QMessageBox.StandardButton.Yes:
                            print("Updating...")
                            
                            # Stash any local changes first
                            print("Saving local changes...")
                            run_command([git_cmd, "stash", "--include-untracked"])
                            
                            reset_cmd = [git_cmd, "reset", "--hard", f"origin/{target_branch}"]
                            if run_command(reset_cmd):
                                print("Update successful.")
                                
                                # Check dependencies
                                print("Verifying dependencies...")
                                run_command([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
                                
                                # Database Migrations
                                print("Checking database migrations...")
                                run_command(["alembic", "upgrade", "head"])
                            else:
                                print("Update failed.")
                        else:
                            print("Update skipped by user.")
                    else:
                        print("Application is up to date.")
                else:
                    print("Failed to fetch updates.")
            else:
                # User mode: check for new tags
                print("Update Mode: User (Target: latest release tag)")
                
                # Fetch all tags
                fetch_tags_cmd = [git_cmd, "fetch", "--tags"]
                if run_command(fetch_tags_cmd):
                    # Get current tag (if on a tag)
                    current_tag_proc = subprocess.run(
                        [git_cmd, "describe", "--tags", "--exact-match", "HEAD"], 
                        capture_output=True, text=True
                    )
                    current_tag = current_tag_proc.stdout.strip() if current_tag_proc.returncode == 0 else None
                    
                    # Get latest tag
                    # Use 'git tag' with sorting instead of 'git describe' to avoid issues
                    # when not on a tagged commit
                    latest_tag_proc = subprocess.run(
                        [git_cmd, "tag", "--sort=-version:refname"], 
                        capture_output=True, text=True
                    )
                    
                    if latest_tag_proc.returncode == 0 and latest_tag_proc.stdout.strip():
                        # Get the first line (latest tag)
                        latest_tag = latest_tag_proc.stdout.strip().split('\n')[0]
                    else:
                        latest_tag = None
                    
                    # Read current __version__ from code
                    version_file = Path("src/wsi_align_and_analyse/__version__.py")
                    current_code_version = None
                    if version_file.exists():
                        try:
                            with open(version_file, 'r', encoding='utf-8') as f:
                                for line in f:
                                    if line.strip().startswith("__version__"):
                                        # Extract version string
                                        current_code_version = line.split("=")[1].strip().strip('"').strip("'")
                                        break
                        except Exception as e:
                            print(f"Warning: Could not read version file: {e}")
                    
                    # Normalize versions for comparison (remove 'v' prefix if present)
                    def normalize_version(v):
                        if v:
                            return v.lstrip('v')
                        return v
                    
                    latest_tag_normalized = normalize_version(latest_tag)
                    current_code_version_normalized = normalize_version(current_code_version)
                    
                    # Debug output
                    print(f"Debug: Current tag: {current_tag}")
                    print(f"Debug: Latest tag: {latest_tag}")
                    print(f"Debug: Code version: {current_code_version}")
                    print(f"Debug: Normalized latest tag: {latest_tag_normalized}")
                    print(f"Debug: Normalized code version: {current_code_version_normalized}")
                    
                    # Check if update is needed
                    needs_update = False
                    update_reason = ""
                    
                    if latest_tag and latest_tag != current_tag and latest_tag_normalized != current_code_version_normalized:
                        needs_update = True
                        update_reason = f"New release available: {latest_tag} (Current tag: {current_tag or 'not on a tag'})"
                    elif latest_tag and current_code_version and latest_tag_normalized != current_code_version_normalized:
                        needs_update = True
                        update_reason = f"Version mismatch: Code version is {current_code_version}, but latest release is {latest_tag}"
                    
                    if needs_update:
                        print(update_reason)
                        
                        # Try to fetch GitHub Release notes via API
                        tag_desc = ""
                        try:
                            import json
                            # GitHub API endpoint for releases
                            api_url = f"https://api.github.com/repos/burlakabogdan/wsi_align_and_analyse/releases/tags/{latest_tag}"
                            
                            # Add authentication if token is available
                            headers = {}
                            if token:
                                headers["Authorization"] = f"token {token}"
                            
                            req = urllib.request.Request(api_url, headers=headers)
                            with urllib.request.urlopen(req, timeout=5) as response:
                                release_data = json.loads(response.read().decode())
                                tag_desc = release_data.get("body", "")
                                if tag_desc:
                                    print("Fetched release notes from GitHub API")
                        except Exception as e:
                            print(f"Could not fetch GitHub release notes: {e}")
                        
                        # Fallback: Get tag annotation or commit message
                        if not tag_desc:
                            tag_desc_proc = subprocess.run(
                                [git_cmd, "tag", "-l", "--format=%(contents)", latest_tag],
                                capture_output=True, text=True, encoding='utf-8', errors='replace'
                            )
                            tag_desc = tag_desc_proc.stdout.strip()
                            
                            # If no annotation, get commit message
                            if not tag_desc:
                                commit_proc = subprocess.run(
                                    [git_cmd, "log", "-1", "--pretty=%B", latest_tag],
                                    capture_output=True, text=True, encoding='utf-8', errors='replace'
                                )
                                tag_desc = commit_proc.stdout.strip()
                        
                        # Convert Markdown to simple HTML for better display
                        def markdown_to_html(md_text):
                            """Simple Markdown to HTML converter for basic formatting."""
                            if not md_text:
                                return "No release notes available."
                            
                            html = md_text
                            # Convert headers to bold text (not huge headers)
                            import re
                            html = re.sub(r'^### (.+)$', r'<p><b>\1</b></p>', html, flags=re.MULTILINE)
                            html = re.sub(r'^## (.+)$', r'<p><b>\1</b></p>', html, flags=re.MULTILINE)
                            html = re.sub(r'^# (.+)$', r'<p><b>\1</b></p>', html, flags=re.MULTILINE)
                            
                            # Convert bold and italic
                            html = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', html)
                            html = re.sub(r'\*(.+?)\*', r'<i>\1</i>', html)
                            html = re.sub(r'`(.+?)`', r'<code style="background-color: #f0f0f0; padding: 2px 4px;">\1</code>', html)
                            
                            # Convert lists
                            lines = html.split('\n')
                            in_list = False
                            result = []
                            for line in lines:
                                if line.strip().startswith('- ') or line.strip().startswith('* '):
                                    if not in_list:
                                        result.append('<ul style="margin-top: 5px; margin-bottom: 5px;">')
                                        in_list = True
                                    result.append(f'<li>{line.strip()[2:]}</li>')
                                else:
                                    if in_list:
                                        result.append('</ul>')
                                        in_list = False
                                    if line.strip():  # Only add non-empty lines
                                        result.append(line)
                            if in_list:
                                result.append('</ul>')
                            
                            html = '<br>'.join(result)
                            return html
                        
                        # Show Dialog
                        from PyQt6.QtWidgets import QMessageBox
                        from PyQt6.QtCore import Qt
                        
                        msg = QMessageBox()
                        msg.setWindowTitle("Update Available")
                        msg.setText(f"<b>A new release is available: {latest_tag}</b>")
                        
                        # Convert release notes to HTML
                        release_notes_html = markdown_to_html(tag_desc)
                        
                        msg.setInformativeText(
                            f"<p><b>Current version:</b> {current_code_version or 'unknown'}</p>"
                            f"<p><b>Release Notes:</b></p>"
                            f"<div style='font-size: 10pt;'>{release_notes_html}</div>"
                            f"<p><b>Do you want to update?</b></p>"
                        )
                        msg.setTextFormat(Qt.TextFormat.RichText)
                        msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                        msg.setDefaultButton(QMessageBox.StandardButton.Yes)
                        
                        ret = msg.exec()
                        
                        if ret == QMessageBox.StandardButton.Yes:
                            # Ask about database backup
                            backup_msg = QMessageBox()
                            backup_msg.setWindowTitle("Database Backup")
                            backup_msg.setText("It is recommended to back up the database before updating.")
                            backup_msg.setInformativeText("Do you want to back up the database?")
                            backup_msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                            backup_msg.setDefaultButton(QMessageBox.StandardButton.Yes)
                            
                            backup_ret = backup_msg.exec()
                            
                            should_proceed = False
                            
                            if backup_ret == QMessageBox.StandardButton.Yes:
                                # Perform backup
                                print("Creating database backup...")
                                
                                # Get backup path from settings
                                backup_path = settings.value("db_backup_path", "")
                                
                                # If no path configured, ask user to select
                                if not backup_path:
                                    from PyQt6.QtWidgets import QFileDialog
                                    backup_path = QFileDialog.getExistingDirectory(
                                        None,
                                        "Select Backup Directory",
                                        os.getcwd()
                                    )
                                    if not backup_path:
                                        print("Backup cancelled - no directory selected.")
                                        print("Update cancelled.")
                                        should_proceed = False
                                    else:
                                        should_proceed = True
                                else:
                                    should_proceed = True
                                
                                if should_proceed:
                                    # Create backup filename
                                    from datetime import datetime
                                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    backup_filename = f"{timestamp}_pre_update_{latest_tag}_backup.db"
                                    
                                    source_db = "wsi_align.db"
                                    if not os.path.exists(source_db):
                                        error_msg = QMessageBox()
                                        error_msg.setIcon(QMessageBox.Icon.Critical)
                                        error_msg.setWindowTitle("Backup Failed")
                                        error_msg.setText("Failed to create backup")
                                        error_msg.setInformativeText(f"File database '{source_db}' not found.")
                                        error_msg.exec()
                                        print(f"Backup failed: Source database '{source_db}' not found.")
                                        print("Update cancelled.")
                                        should_proceed = False
                                    else:
                                        dest_path = os.path.join(backup_path, backup_filename)
                                        
                                        try:
                                            shutil.copy2(source_db, dest_path)
                                            print(f"Backup created successfully: {dest_path}")
                                            should_proceed = True
                                        except Exception as e:
                                            error_msg = QMessageBox()
                                            error_msg.setIcon(QMessageBox.Icon.Critical)
                                            error_msg.setWindowTitle("Backup Failed")
                                            error_msg.setText("Failed to create backup")
                                            error_msg.setInformativeText(f"Error: {str(e)}")
                                            error_msg.exec()
                                            print(f"Backup failed: {e}")
                                            print("Update cancelled.")
                                            should_proceed = False
                            else:
                                # User declined backup, show warning
                                warning_msg = QMessageBox()
                                warning_msg.setIcon(QMessageBox.Icon.Warning)
                                warning_msg.setWindowTitle("Warning")
                                warning_msg.setText("Updating without backup may result in data loss.")
                                warning_msg.setInformativeText("Do you want to proceed?")
                                warning_msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                                warning_msg.setDefaultButton(QMessageBox.StandardButton.No)
                                
                                warning_ret = warning_msg.exec()
                                should_proceed = (warning_ret == QMessageBox.StandardButton.Yes)
                                
                                if not should_proceed:
                                    print("Update cancelled by user (no backup).")
                            
                            # Proceed with update if approved
                            if should_proceed:
                                print(f"Updating to {latest_tag}...")
                                
                                # Stash any local changes first
                                print("Saving local changes...")
                                run_command([git_cmd, "stash", "--include-untracked"])
                                
                                # Checkout the tag
                                checkout_cmd = [git_cmd, "checkout", "--force", latest_tag]
                                if run_command(checkout_cmd):
                                    print("Update successful.")
                                    
                                    # Check dependencies
                                    print("Verifying dependencies...")
                                    run_command([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
                                    
                                    # Database Migrations
                                    print("Checking database migrations...")
                                    run_command(["alembic", "upgrade", "head"])
                                else:
                                    print("Update failed.")
                        else:
                            print("Update skipped by user.")
                    elif latest_tag:
                        print(f"Application is up to date (release {latest_tag}, code version {current_code_version}).")
                    else:
                        print("No release tags found in repository.")
                else:
                    print("Failed to fetch tags.")

    # 7. Launch Application
    print("Starting application...")
    print("--------------------------------------------------")

    try:
        # Ensure child process can see our package
        env = os.environ.copy()
        
        # Build PYTHONPATH: include project root and src (if exists)
        extra_paths = [str(ROOT)]
        if SRC.exists():
            extra_paths.append(str(SRC))
        
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            env["PYTHONPATH"] = os.pathsep.join(extra_paths) + os.pathsep + existing_pp
        else:
            env["PYTHONPATH"] = os.pathsep.join(extra_paths)

        subprocess.call(
            [sys.executable, "-m", "wsi_align_and_analyse.gui"],
            env=env
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
