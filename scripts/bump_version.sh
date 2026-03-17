#!/usr/bin/env bash
# Script to bump version, tag, and create GitHub release
# Usage: ./scripts/bump_version.sh [version]
# Example: ./scripts/bump_version.sh 0.2.6-alpha

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

VERSION_FILE="src/wsi_align_and_analyse/__version__.py"

confirm_action() {
    local prompt="$1"
    local answer
    echo -ne "${prompt} (y/n): "
    read -r answer
    [[ "$answer" == "y" ]]
}

stop_with_error() {
    local message="$1"
    echo -e "${RED}Error: ${message}${NC}" >&2
    exit 1
}

print_section() {
    local title="$1"
    shift
    if [ "$#" -eq 0 ]; then
        return
    fi

    echo "$title"
    local item
    for item in "$@"; do
        echo "- $item"
    done
    echo
}

build_release_notes() {
    local previous_tag="$1"
    local new_tag="$2"
    shift 2

    local -a subjects=("$@")
    local -a features=()
    local -a fixes=()
    local -a docs=()
    local -a tests=()
    local -a maintenance=()
    local -a other=()

    local subject clean
    for subject in "${subjects[@]}"; do
        if [ -z "${subject//[[:space:]]/}" ]; then
            continue
        fi

        clean="$(printf '%s' "$subject" | sed -E 's/^[a-zA-Z]+(\([^)]+\))?!?:[[:space:]]*//')"

        if [[ "$subject" =~ ^feat(\(|:|!) ]]; then
            features+=("$clean")
        elif [[ "$subject" =~ ^fix(\(|:|!) ]]; then
            fixes+=("$clean")
        elif [[ "$subject" =~ ^docs(\(|:|!) ]]; then
            docs+=("$clean")
        elif [[ "$subject" =~ ^test(\(|:|!) ]]; then
            tests+=("$clean")
        elif [[ "$subject" =~ ^(chore|build|ci|perf|refactor)(\(|:|!) ]]; then
            maintenance+=("$clean")
        else
            other+=("$subject")
        fi
    done

    {
        echo "## What's Changed"
        echo

        if [ "${#subjects[@]}" -eq 0 ]; then
            echo "- No code changes since previous version."
            echo
        else
            print_section "### Features" "${features[@]}"
            print_section "### Fixes" "${fixes[@]}"
            print_section "### Documentation" "${docs[@]}"
            print_section "### Tests" "${tests[@]}"
            print_section "### Maintenance" "${maintenance[@]}"
            print_section "### Other" "${other[@]}"
        fi

        if [ -n "$previous_tag" ]; then
            echo "**Full Changelog**: $previous_tag...$new_tag"
        else
            echo "**Full Changelog**: initial history...$new_tag"
        fi
    }
}

if [ ! -d ".git" ]; then
    stop_with_error "Not in a git repository"
fi

if [ ! -f "$VERSION_FILE" ]; then
    stop_with_error "Version file not found: $VERSION_FILE"
fi

if grep -qE '^[[:space:]]*__version__[[:space:]]*=' "$VERSION_FILE"; then
    CURRENT_VERSION="$(grep -m1 -E '^[[:space:]]*__version__[[:space:]]*=' "$VERSION_FILE" | sed -E 's/^[[:space:]]*__version__[[:space:]]*=[[:space:]]*["'"'"']([^"'"'"']+)["'"'"'].*/\1/')"
    echo -e "${CYAN}Current version: $CURRENT_VERSION${NC}"
else
    stop_with_error "Could not parse current version from $VERSION_FILE"
fi

if [ -z "${1:-}" ]; then
    echo -ne "${CYAN}Enter new version (e.g., 0.2.6-alpha, 1.0.0): ${NC}"
    read -r NEW_VERSION
    if [ -z "$NEW_VERSION" ]; then
        stop_with_error "Version cannot be empty"
    fi
else
    NEW_VERSION="$1"
fi

if ! printf '%s' "$NEW_VERSION" | grep -qE '^[0-9]+\.[0-9]+(\.[0-9]+)?(-[a-zA-Z0-9.-]+)?$'; then
    echo -e "${YELLOW}Warning: Version format looks unusual: $NEW_VERSION${NC}"
    echo -e "${YELLOW}Expected format: X.Y or X.Y.Z or X.Y.Z-suffix${NC}"
    if ! confirm_action "Continue anyway?"; then
        echo -e "${YELLOW}Aborted.${NC}"
        exit 0
    fi
fi

if [ "$NEW_VERSION" = "$CURRENT_VERSION" ]; then
    stop_with_error "New version is the same as current version"
fi

if [ -n "$(git status --porcelain)" ]; then
    echo -e "\n${YELLOW}Warning: You have uncommitted changes:${NC}"
    git status --porcelain
    if ! confirm_action "Continue anyway?"; then
        echo -e "${YELLOW}Aborted. Please commit or stash your changes first.${NC}"
        exit 0
    fi
fi

if [ -n "$(git tag -l "$NEW_VERSION")" ]; then
    stop_with_error "Tag '$NEW_VERSION' already exists locally"
fi

if ! git remote get-url origin >/dev/null 2>&1; then
    stop_with_error "Remote 'origin' was not found"
fi

if ! REMOTE_TAG_INFO="$(git ls-remote --tags origin "refs/tags/$NEW_VERSION")"; then
    stop_with_error "Failed to check remote tags on origin"
fi

if [ -n "$REMOTE_TAG_INFO" ]; then
    stop_with_error "Tag '$NEW_VERSION' already exists on origin"
fi

CURRENT_VERSION_TAG="$(git tag -l "$CURRENT_VERSION")"
PREVIOUS_TAG=""
if [ -n "$CURRENT_VERSION_TAG" ]; then
    PREVIOUS_TAG="$CURRENT_VERSION_TAG"
else
    while IFS= read -r tag; do
        PREVIOUS_TAG="$tag"
        break
    done < <(git tag --sort=-version:refname)
fi

COMMIT_LOG=""
if [ -n "$PREVIOUS_TAG" ]; then
    if ! COMMIT_LOG="$(git log --pretty=format:%s "$PREVIOUS_TAG..HEAD")"; then
        stop_with_error "Failed to read commit history from $PREVIOUS_TAG"
    fi
else
    if ! COMMIT_LOG="$(git log --pretty=format:%s)"; then
        stop_with_error "Failed to read commit history"
    fi
fi

COMMIT_SUBJECTS=()
if [ -n "$COMMIT_LOG" ]; then
    while IFS= read -r line; do
        if [ -n "${line//[[:space:]]/}" ]; then
            COMMIT_SUBJECTS+=("$line")
        fi
    done <<< "$COMMIT_LOG"
fi

RELEASE_NOTES="$(build_release_notes "$PREVIOUS_TAG" "$NEW_VERSION" "${COMMIT_SUBJECTS[@]}")"

echo -e "\n${CYAN}=== Version Bump Summary ===${NC}"
echo -e "${CYAN}Current version: $CURRENT_VERSION${NC}"
echo -e "${GREEN}New version:     $NEW_VERSION${NC}"
echo -e "${CYAN}Version file:    $VERSION_FILE${NC}"
if [ -n "$PREVIOUS_TAG" ]; then
    echo -e "${CYAN}Previous tag:    $PREVIOUS_TAG${NC}"
else
    echo -e "${YELLOW}Previous tag:    (none)${NC}"
fi

echo -e "\n${CYAN}=== Generated Release Notes Preview ===${NC}"
echo "$RELEASE_NOTES"

if ! confirm_action "\nProceed with version bump?"; then
    echo -e "${YELLOW}Aborted.${NC}"
    exit 0
fi

echo -e "\n${CYAN}Updating version file...${NC}"
sed -i.bak -E "s/(__version__[[:space:]]*=[[:space:]]*[\"']).*([\"'])/\1$NEW_VERSION\2/" "$VERSION_FILE"
rm -f "${VERSION_FILE}.bak"

VERIFIED_VERSION="$(grep -m1 -E '^[[:space:]]*__version__[[:space:]]*=' "$VERSION_FILE" | sed -E 's/^[[:space:]]*__version__[[:space:]]*=[[:space:]]*["'"'"']([^"'"'"']+)["'"'"'].*/\1/')"
if [ "$VERIFIED_VERSION" = "$NEW_VERSION" ]; then
    echo -e "${GREEN}[OK] Version file updated successfully${NC}"
else
    stop_with_error "Version verification failed. Expected: $NEW_VERSION, Got: $VERIFIED_VERSION"
fi

echo -e "${CYAN}Adding version file to git...${NC}"
git add "$VERSION_FILE"
echo -e "${GREEN}[OK] File added to git${NC}"

COMMIT_MESSAGE="Bump version to $NEW_VERSION"
echo -e "${CYAN}Creating commit: $COMMIT_MESSAGE${NC}"
git commit -m "$COMMIT_MESSAGE"
echo -e "${GREEN}[OK] Commit created${NC}"

echo -e "${CYAN}Creating tag: $NEW_VERSION${NC}"
git tag -a "$NEW_VERSION" -m "Release $NEW_VERSION"
echo -e "${GREEN}[OK] Tag created${NC}"

echo -e "\n${GREEN}=== Ready to Push and Release ===${NC}"
echo -e "${CYAN}The following will be published:${NC}"
echo -e "${CYAN}  - Commit:  $COMMIT_MESSAGE${NC}"
echo -e "${CYAN}  - Tag:     $NEW_VERSION${NC}"
echo -e "${CYAN}  - Release: Release $NEW_VERSION${NC}"

if ! confirm_action "Push and create GitHub release now?"; then
    echo -e "\n${YELLOW}=== Local Changes Only ===${NC}"
    echo -e "${GREEN}Version bumped to $NEW_VERSION locally${NC}"
    echo -e "${CYAN}To publish later, run:${NC}"
    echo -e "${CYAN}  git push${NC}"
    echo -e "${CYAN}  git push origin $NEW_VERSION${NC}"
    echo -e "${CYAN}  gh release create $NEW_VERSION --title \"Release $NEW_VERSION\" --notes-file <path-to-notes> --verify-tag${NC}"
    echo
    exit 0
fi

if ! command -v gh >/dev/null 2>&1; then
    stop_with_error "GitHub CLI (gh) is not installed"
fi

if ! gh auth status >/dev/null 2>&1; then
    stop_with_error "GitHub CLI is not authenticated. Run: gh auth login"
fi

if gh release view "$NEW_VERSION" >/dev/null 2>&1; then
    stop_with_error "GitHub release '$NEW_VERSION' already exists"
fi

echo -e "\n${CYAN}Pushing commit...${NC}"
git push
echo -e "${GREEN}[OK] Commit pushed${NC}"

echo -e "${CYAN}Pushing tag...${NC}"
git push origin "$NEW_VERSION"
echo -e "${GREEN}[OK] Tag pushed${NC}"

RELEASE_NOTES_FILE="$(mktemp)"
cleanup() {
    rm -f "$RELEASE_NOTES_FILE"
}
trap cleanup EXIT
printf '%s\n' "$RELEASE_NOTES" > "$RELEASE_NOTES_FILE"

echo -e "${CYAN}Creating GitHub release...${NC}"
if ! RELEASE_URL="$(gh release create "$NEW_VERSION" --title "Release $NEW_VERSION" --notes-file "$RELEASE_NOTES_FILE" --verify-tag)"; then
    stop_with_error "Failed to create GitHub release"
fi

echo -e "${GREEN}[OK] Release created${NC}"
echo -e "${GREEN}Release URL: $RELEASE_URL${NC}"
echo -e "\n${GREEN}=== Success ===${NC}"
echo -e "${GREEN}Version bumped to $NEW_VERSION, pushed, and released${NC}"
echo
