# Script to bump version, tag, and create GitHub release
# Usage: .\scripts\bump_version.ps1 [version]
# Example: .\scripts\bump_version.ps1 0.2.6-alpha

param(
    [Parameter(Mandatory=$false)]
    [string]$NewVersion
)

$ErrorColor = "Red"
$SuccessColor = "Green"
$InfoColor = "Cyan"
$WarningColor = "Yellow"

$VersionFile = "src\wsi_align_and_analyse\__version__.py"

function Confirm-Action {
    param(
        [Parameter(Mandatory=$true)]
        [string]$Prompt
    )

    Write-Host "$Prompt (y/n): " -NoNewline
    $answer = Read-Host
    return $answer -eq "y"
}

function Stop-WithError {
    param(
        [Parameter(Mandatory=$true)]
        [string]$Message
    )

    Write-Host "Error: $Message" -ForegroundColor $ErrorColor
    exit 1
}

function Build-ReleaseNotes {
    param(
        [Parameter(Mandatory=$false)]
        [string]$PreviousTag,
        [Parameter(Mandatory=$false)]
        [string[]]$CommitSubjects = @(),
        [Parameter(Mandatory=$true)]
        [string]$NewTag
    )

    $features = New-Object System.Collections.Generic.List[string]
    $fixes = New-Object System.Collections.Generic.List[string]
    $docs = New-Object System.Collections.Generic.List[string]
    $tests = New-Object System.Collections.Generic.List[string]
    $maintenance = New-Object System.Collections.Generic.List[string]
    $other = New-Object System.Collections.Generic.List[string]

    foreach ($subject in $CommitSubjects) {
        if (-not $subject) {
            continue
        }

        $trimmed = $subject.Trim()
        if (-not $trimmed) {
            continue
        }

        $cleanSubject = $trimmed -replace '^[a-zA-Z]+(\([^)]+\))?!?:\s*', ''

        if ($trimmed -match '^feat(\(|:|!)') {
            $features.Add($cleanSubject)
        } elseif ($trimmed -match '^fix(\(|:|!)') {
            $fixes.Add($cleanSubject)
        } elseif ($trimmed -match '^docs(\(|:|!)') {
            $docs.Add($cleanSubject)
        } elseif ($trimmed -match '^test(\(|:|!)') {
            $tests.Add($cleanSubject)
        } elseif ($trimmed -match '^(chore|build|ci|perf|refactor)(\(|:|!)') {
            $maintenance.Add($cleanSubject)
        } else {
            $other.Add($trimmed)
        }
    }

    $lines = New-Object System.Collections.Generic.List[string]
    $lines.Add("## What's Changed")
    $lines.Add("")

    if ($CommitSubjects.Count -eq 0) {
        $lines.Add("- No code changes since previous version.")
        $lines.Add("")
    } else {
        if ($features.Count -gt 0) {
            $lines.Add("### Features")
            foreach ($item in $features) {
                $lines.Add("- $item")
            }
            $lines.Add("")
        }

        if ($fixes.Count -gt 0) {
            $lines.Add("### Fixes")
            foreach ($item in $fixes) {
                $lines.Add("- $item")
            }
            $lines.Add("")
        }

        if ($docs.Count -gt 0) {
            $lines.Add("### Documentation")
            foreach ($item in $docs) {
                $lines.Add("- $item")
            }
            $lines.Add("")
        }

        if ($tests.Count -gt 0) {
            $lines.Add("### Tests")
            foreach ($item in $tests) {
                $lines.Add("- $item")
            }
            $lines.Add("")
        }

        if ($maintenance.Count -gt 0) {
            $lines.Add("### Maintenance")
            foreach ($item in $maintenance) {
                $lines.Add("- $item")
            }
            $lines.Add("")
        }

        if ($other.Count -gt 0) {
            $lines.Add("### Other")
            foreach ($item in $other) {
                $lines.Add("- $item")
            }
            $lines.Add("")
        }
    }

    if ($PreviousTag) {
        $lines.Add("**Full Changelog**: $PreviousTag...$NewTag")
    } else {
        $lines.Add("**Full Changelog**: initial history...$NewTag")
    }

    return ($lines -join [Environment]::NewLine).Trim()
}

if (-not (Test-Path ".git")) {
    Stop-WithError "Not in a git repository"
}

if (-not (Test-Path $VersionFile)) {
    Stop-WithError "Version file not found: $VersionFile"
}

$Content = Get-Content $VersionFile -Raw
if ($Content -match '__version__\s*=\s*["'']([^"'']+)["'']') {
    $CurrentVersion = $Matches[1]
    Write-Host "Current version: $CurrentVersion" -ForegroundColor $InfoColor
} else {
    Stop-WithError "Could not parse current version from $VersionFile"
}

if (-not $NewVersion) {
    Write-Host "`nEnter new version (e.g., 0.2.6-alpha, 1.0.0): " -ForegroundColor $InfoColor -NoNewline
    $NewVersion = Read-Host

    if (-not $NewVersion) {
        Stop-WithError "Version cannot be empty"
    }
}

if ($NewVersion -notmatch '^\d+\.\d+(\.\d+)?(-[a-zA-Z0-9.-]+)?$') {
    Write-Host "Warning: Version format looks unusual: $NewVersion" -ForegroundColor $WarningColor
    Write-Host "Expected format: X.Y or X.Y.Z or X.Y.Z-suffix" -ForegroundColor $WarningColor
    if (-not (Confirm-Action "Continue anyway?")) {
        Write-Host "Aborted." -ForegroundColor $WarningColor
        exit 0
    }
}

if ($NewVersion -eq $CurrentVersion) {
    Stop-WithError "New version is the same as current version"
}

$GitStatus = git status --porcelain
if ($GitStatus) {
    Write-Host "`nWarning: You have uncommitted changes:" -ForegroundColor $WarningColor
    Write-Host $GitStatus
    if (-not (Confirm-Action "Continue anyway?")) {
        Write-Host "Aborted. Please commit or stash your changes first." -ForegroundColor $WarningColor
        exit 0
    }
}

$TagExistsLocal = git tag -l "$NewVersion"
if ($TagExistsLocal) {
    Stop-WithError "Tag '$NewVersion' already exists locally"
}

$TagExistsRemote = git ls-remote --tags origin "refs/tags/$NewVersion"
if ($LASTEXITCODE -eq 0 -and $TagExistsRemote) {
    Stop-WithError "Tag '$NewVersion' already exists on origin"
}

$CurrentVersionTag = git tag -l "$CurrentVersion" | Select-Object -First 1
$PreviousTag = $null
if ($CurrentVersionTag) {
    $PreviousTag = $CurrentVersionTag
} else {
    $PreviousTag = git tag --sort=-version:refname | Select-Object -First 1
}

if ($PreviousTag) {
    $CommitSubjects = @(git log --pretty=format:"%s" "$PreviousTag..HEAD")
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "Failed to read commit history from $PreviousTag"
    }
} else {
    $CommitSubjects = @(git log --pretty=format:"%s")
    if ($LASTEXITCODE -ne 0) {
        Stop-WithError "Failed to read commit history"
    }
}

$CommitSubjects = @($CommitSubjects | Where-Object { $_ -and $_.Trim() -ne "" })
$ReleaseNotes = Build-ReleaseNotes -PreviousTag $PreviousTag -CommitSubjects $CommitSubjects -NewTag $NewVersion

Write-Host "`n=== Version Bump Summary ===" -ForegroundColor $InfoColor
Write-Host "Current version: $CurrentVersion" -ForegroundColor $InfoColor
Write-Host "New version:     $NewVersion" -ForegroundColor $SuccessColor
Write-Host "Version file:    $VersionFile" -ForegroundColor $InfoColor
if ($PreviousTag) {
    Write-Host "Previous tag:    $PreviousTag" -ForegroundColor $InfoColor
} else {
    Write-Host "Previous tag:    (none)" -ForegroundColor $WarningColor
}

Write-Host "`n=== Generated Release Notes Preview ===" -ForegroundColor $InfoColor
Write-Host $ReleaseNotes

if (-not (Confirm-Action "`nProceed with version bump?")) {
    Write-Host "Aborted." -ForegroundColor $WarningColor
    exit 0
}

Write-Host "`nUpdating version file..." -ForegroundColor $InfoColor
$NewContent = $Content -replace '(?<prefix>__version__\s*=\s*["''])([^"'']+)(?<suffix>["''])', "`${prefix}$NewVersion`${suffix}"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Resolve-Path $VersionFile), $NewContent, $Utf8NoBom)

$VerifyContent = Get-Content $VersionFile -Raw
if ($VerifyContent -match '__version__\s*=\s*["'']([^"'']+)["'']') {
    $VerifiedVersion = $Matches[1]
    if ($VerifiedVersion -eq $NewVersion) {
        Write-Host "[OK] Version file updated successfully" -ForegroundColor $SuccessColor
    } else {
        Stop-WithError "Version verification failed. Expected: $NewVersion, Got: $VerifiedVersion"
    }
} else {
    Stop-WithError "Could not verify version update"
}

Write-Host "Adding version file to git..." -ForegroundColor $InfoColor
git add $VersionFile
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "Failed to add file to git"
}
Write-Host "[OK] File added to git" -ForegroundColor $SuccessColor

$CommitMessage = "Bump version to $NewVersion"
Write-Host "Creating commit: $CommitMessage" -ForegroundColor $InfoColor
git commit -m $CommitMessage
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "Failed to create commit"
}
Write-Host "[OK] Commit created" -ForegroundColor $SuccessColor

Write-Host "Creating tag: $NewVersion" -ForegroundColor $InfoColor
git tag -a $NewVersion -m "Release $NewVersion"
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "Failed to create tag"
}
Write-Host "[OK] Tag created" -ForegroundColor $SuccessColor

Write-Host "`n=== Ready to Push and Release ===" -ForegroundColor $SuccessColor
Write-Host "The following will be published:" -ForegroundColor $InfoColor
Write-Host "  - Commit:  $CommitMessage" -ForegroundColor $InfoColor
Write-Host "  - Tag:     $NewVersion" -ForegroundColor $InfoColor
Write-Host "  - Release: Release $NewVersion" -ForegroundColor $InfoColor

if (-not (Confirm-Action "Push and create GitHub release now?")) {
    Write-Host "`n=== Local Changes Only ===" -ForegroundColor $WarningColor
    Write-Host "Version bumped to $NewVersion locally" -ForegroundColor $SuccessColor
    Write-Host "To publish later, run:" -ForegroundColor $InfoColor
    Write-Host "  git push" -ForegroundColor $InfoColor
    Write-Host "  git push origin $NewVersion" -ForegroundColor $InfoColor
    Write-Host "  gh release create $NewVersion --title \"Release $NewVersion\" --notes-file <path-to-notes> --verify-tag" -ForegroundColor $InfoColor
    Write-Host ""
    exit 0
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    Stop-WithError "GitHub CLI (gh) is not installed. Install it to create a release"
}

gh auth status *> $null
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "GitHub CLI is not authenticated. Run: gh auth login"
}

gh release view $NewVersion *> $null
if ($LASTEXITCODE -eq 0) {
    Stop-WithError "GitHub release '$NewVersion' already exists"
}

Write-Host "`nPushing commit..." -ForegroundColor $InfoColor
git push
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "Failed to push commit"
}
Write-Host "[OK] Commit pushed" -ForegroundColor $SuccessColor

Write-Host "Pushing tag..." -ForegroundColor $InfoColor
git push origin $NewVersion
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "Failed to push tag"
}
Write-Host "[OK] Tag pushed" -ForegroundColor $SuccessColor

$ReleaseNotesFile = Join-Path $env:TEMP "release-notes-$NewVersion.md"
Set-Content -Path $ReleaseNotesFile -Value $ReleaseNotes -Encoding UTF8

Write-Host "Creating GitHub release..." -ForegroundColor $InfoColor
$ReleaseUrl = gh release create $NewVersion --title "Release $NewVersion" --notes-file "$ReleaseNotesFile" --verify-tag
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "Failed to create GitHub release"
}

if (Test-Path $ReleaseNotesFile) {
    Remove-Item $ReleaseNotesFile -Force
}

Write-Host "[OK] Release created" -ForegroundColor $SuccessColor
Write-Host "Release URL: $ReleaseUrl" -ForegroundColor $SuccessColor
Write-Host "`n=== Success ===" -ForegroundColor $SuccessColor
Write-Host "Version bumped to $NewVersion, pushed, and released" -ForegroundColor $SuccessColor
Write-Host ""
