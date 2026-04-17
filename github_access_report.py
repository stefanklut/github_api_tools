#!/usr/bin/env python3
"""
GitHub Access Report Tool

Generates a report of all users with write (or higher) access across every
repository in a GitHub organization.  Outside collaborators on private
repositories are highlighted explicitly, addressing the audit need described in
https://github.com/orgs/community/discussions/23739.
"""

import argparse
import csv
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import requests
from dotenv import find_dotenv, load_dotenv
from tabulate import tabulate

# Load environment variables from a .env file if present (searches upward)
load_dotenv(find_dotenv())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"

# Permissions that constitute "write access or higher"
WRITE_PERMISSIONS = ("push", "maintain", "admin")


# ---------------------------------------------------------------------------
# GitHub API client
# ---------------------------------------------------------------------------


class GitHubClient:
    """Thin wrapper around the GitHub REST API v3."""

    def __init__(self, token: str) -> None:
        """
        Initialise the client with a personal access token.

        Args:
            token (str): A GitHub personal access token with at least
                ``repo`` and ``read:org`` scopes.
        """
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )

    def get(self, endpoint: str, params: Optional[dict] = None) -> dict | list:
        """
        Make a single GET request and return the parsed JSON body.

        Args:
            endpoint (str): API path relative to ``GITHUB_API_BASE``
                (e.g. ``/orgs/my-org/repos``).
            params (dict, optional): Query-string parameters.

        Returns:
            dict | list: Parsed JSON response.

        Raises:
            requests.HTTPError: On non-2xx responses after rate-limit waits.
        """
        url = f"{GITHUB_API_BASE}{endpoint}"
        response = self._session.get(url, params=params)
        self._handle_rate_limit(response)
        response.raise_for_status()
        return response.json()

    def paginate(self, endpoint: str, params: Optional[dict] = None) -> list:
        """
        Iterate through all pages of a GitHub REST API endpoint.

        Args:
            endpoint (str): API path relative to ``GITHUB_API_BASE``.
            params (dict, optional): Extra query-string parameters.  The
                ``page`` and ``per_page`` keys are managed internally.

        Returns:
            list: All items collected across every page.
        """
        results: list = []
        page = 1
        per_page = 100
        base_params = {**(params or {}), "per_page": per_page}

        while True:
            base_params["page"] = page
            url = f"{GITHUB_API_BASE}{endpoint}"
            response = self._session.get(url, params=base_params)
            self._handle_rate_limit(response)
            response.raise_for_status()

            data = response.json()
            if not data:
                break

            results.extend(data)

            if len(data) < per_page:
                break

            page += 1

        return results

    def _handle_rate_limit(self, response: requests.Response) -> None:
        """
        Pause execution when the GitHub rate limit has been reached.

        Args:
            response (requests.Response): The HTTP response to inspect.
        """
        is_rate_limited = response.status_code == 429 or (response.status_code == 403 and "rate limit" in response.text.lower())

        if is_rate_limited:
            reset_timestamp = int(response.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait_seconds = max(reset_timestamp - int(time.time()), 1)
            logger.warning("Rate limit reached. Waiting %d seconds…", wait_seconds)
            time.sleep(wait_seconds)

        remaining = response.headers.get("X-RateLimit-Remaining")
        if remaining is not None and int(remaining) < 10:
            logger.warning("Rate limit nearly exhausted: %s requests remaining.", remaining)


# ---------------------------------------------------------------------------
# Data-fetching helpers
# ---------------------------------------------------------------------------


def get_org_repos(client: GitHubClient, org: str, repo_type: str = "all") -> list[dict]:
    """
    Fetch every repository belonging to an organisation.

    Args:
        client (GitHubClient): Authenticated API client.
        org (str): GitHub organisation login.
        repo_type (str): One of ``all``, ``public``, ``private``, ``forks``,
            ``sources``, ``member``, or ``internal``.  Defaults to ``all``.

    Returns:
        list[dict]: Raw repository objects returned by the API.
    """
    logger.info("Fetching repositories for organisation: %s", org)
    repos = client.paginate(f"/orgs/{org}/repos", params={"type": repo_type})
    logger.info("Found %d repositories.", len(repos))
    return repos


def get_repo_collaborators(
    client: GitHubClient,
    owner: str,
    repo: str,
    affiliation: str = "all",
) -> list[dict]:
    """
    Fetch collaborators for a single repository.

    Args:
        client (GitHubClient): Authenticated API client.
        owner (str): Organisation or user login that owns the repository.
        repo (str): Repository name.
        affiliation (str): One of ``all``, ``direct``, or ``outside``.
            Defaults to ``all``.

    Returns:
        list[dict]: Collaborator objects (each contains a ``permissions`` dict).
    """
    return client.paginate(
        f"/repos/{owner}/{repo}/collaborators",
        params={"affiliation": affiliation},
    )


def get_repo_teams(client: GitHubClient, owner: str, repo: str) -> list[dict]:
    """
    Fetch teams that have been granted access to a repository.

    Args:
        client (GitHubClient): Authenticated API client.
        owner (str): Organisation or user login that owns the repository.
        repo (str): Repository name.

    Returns:
        list[dict]: Team objects including their ``permission`` field.
    """
    return client.paginate(f"/repos/{owner}/{repo}/teams")


# ---------------------------------------------------------------------------
# Permission helpers
# ---------------------------------------------------------------------------


def has_write_access(permissions: dict) -> bool:
    """
    Return ``True`` when the permissions dict represents write access or higher.

    Args:
        permissions (dict): The ``permissions`` object from a collaborator
            API response (keys: ``pull``, ``triage``, ``push``, ``maintain``,
            ``admin``).

    Returns:
        bool: Whether any write-or-higher permission flag is set.
    """
    return any(permissions.get(permission, False) for permission in WRITE_PERMISSIONS)


def determine_permission_level(permissions: dict) -> str:
    """
    Return the highest permission level name from a permissions dict.

    Args:
        permissions (dict): The ``permissions`` object from a collaborator
            API response.

    Returns:
        str: One of ``admin``, ``maintain``, ``write``, ``triage``, or
            ``read``.
    """
    if permissions.get("admin"):
        return "admin"
    if permissions.get("maintain"):
        return "maintain"
    if permissions.get("push"):
        return "write"
    if permissions.get("triage"):
        return "triage"
    return "read"


# ---------------------------------------------------------------------------
# Report building
# ---------------------------------------------------------------------------


def build_collaborator_rows(
    client: GitHubClient,
    org: str,
    repos: list[dict],
    private_only: bool = False,
    outside_only: bool = False,
) -> list[dict]:
    """
    Build report rows for direct collaborators with write-or-higher access.

    For each qualifying repository the function fetches:
    - All collaborators (or outside-only when ``outside_only`` is ``True``).
    - The set of outside collaborators (to populate the flag column when
      ``outside_only`` is ``False``).

    Args:
        client (GitHubClient): Authenticated API client.
        org (str): GitHub organisation login.
        repos (list[dict]): Repository objects as returned by the API.
        private_only (bool): When ``True``, skip public repositories.
        outside_only (bool): When ``True``, only include outside collaborators.

    Returns:
        list[dict]: One entry per (repository, user) pair where the user has
            write-or-higher access.
    """
    report_rows: list[dict] = []

    for repo in repos:
        repo_name = repo["name"]
        is_private = repo["private"]
        visibility = "private" if is_private else "public"

        if private_only and not is_private:
            continue

        logger.info("Processing %s repo: %s", visibility, repo_name)

        # Determine which outside collaborators exist so we can flag them.
        if outside_only:
            # No need for a separate lookup – every result *is* outside.
            outside_logins: set[str] = set()
        else:
            try:
                outside_collaborators = get_repo_collaborators(client, org, repo_name, affiliation="outside")
                outside_logins = {user["login"] for user in outside_collaborators}
            except requests.HTTPError as error:
                logger.warning(
                    "Could not fetch outside collaborators for %s: %s",
                    repo_name,
                    error,
                )
                outside_logins = set()

        # Fetch the main collaborator list.
        affiliation = "outside" if outside_only else "all"
        try:
            collaborators = get_repo_collaborators(client, org, repo_name, affiliation=affiliation)
        except requests.HTTPError as error:
            logger.warning("Could not fetch collaborators for %s: %s", repo_name, error)
            continue

        for collaborator in collaborators:
            username = collaborator["login"]
            permissions = collaborator.get("permissions", {})

            if not has_write_access(permissions):
                continue

            is_outside = outside_only or (username in outside_logins)

            report_rows.append(
                {
                    "organization": org,
                    "repository": repo_name,
                    "visibility": visibility,
                    "username": username,
                    "permission_level": determine_permission_level(permissions),
                    "is_outside_collaborator": is_outside,
                    "repo_url": repo["html_url"],
                    "user_url": f"https://github.com/{username}",
                }
            )

    return report_rows


def build_team_rows(
    client: GitHubClient,
    org: str,
    repos: list[dict],
    private_only: bool = False,
) -> list[dict]:
    """
    Build report rows for teams that have write-or-higher access to repositories.

    Args:
        client (GitHubClient): Authenticated API client.
        org (str): GitHub organisation login.
        repos (list[dict]): Repository objects as returned by the API.
        private_only (bool): When ``True``, skip public repositories.

    Returns:
        list[dict]: One entry per (repository, team) pair where the team has
            write-or-higher access.
    """
    team_write_permissions = {"push", "maintain", "admin"}
    report_rows: list[dict] = []

    for repo in repos:
        repo_name = repo["name"]
        is_private = repo["private"]
        visibility = "private" if is_private else "public"

        if private_only and not is_private:
            continue

        try:
            teams = get_repo_teams(client, org, repo_name)
        except requests.HTTPError as error:
            logger.warning("Could not fetch teams for %s: %s", repo_name, error)
            continue

        for team in teams:
            team_permission = team.get("permission", "")
            if team_permission not in team_write_permissions:
                continue

            report_rows.append(
                {
                    "organization": org,
                    "repository": repo_name,
                    "visibility": visibility,
                    "team_name": team["name"],
                    "team_slug": team["slug"],
                    "permission_level": team_permission,
                    "team_url": f"https://github.com/orgs/{org}/teams/{team['slug']}",
                    "repo_url": repo["html_url"],
                }
            )

    return report_rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def print_collaborator_report(rows: list[dict]) -> None:
    """
    Print the collaborator report as a formatted console table.

    Args:
        rows (list[dict]): Report rows produced by :func:`build_collaborator_rows`.
    """
    if not rows:
        print("No users with write access found matching the criteria.")
        return

    # Highlight outside collaborators on private repos
    table_data = [
        [
            row["repository"],
            row["visibility"],
            row["username"],
            row["permission_level"],
            "YES" if row["is_outside_collaborator"] else "no",
        ]
        for row in rows
    ]

    headers = ["Repository", "Visibility", "Username", "Permission", "Outside Collaborator"]
    print("\n=== Collaborator Access Report ===\n")
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

    print(f"\nTotal entries : {len(rows)}")

    # Analyze for potential policy violations and print concise findings
    violations = analyze_policy_violations(rows)

    print("\n=== Potential Policy Violations ===")

    o_pa = violations.get("outside_private_admins", [])
    if o_pa:
        print(f"\nOutside collaborators with ADMIN on private repos: {len(o_pa)}")
        for v in o_pa[:10]:
            print(f" - {v['username']} on {v['repository']} ({v['repo_url']})")

    o_pm = violations.get("outside_private_maintain", [])
    if o_pm:
        print(f"\nOutside collaborators with MAINTAIN on private repos: {len(o_pm)}")
        for v in o_pm[:10]:
            print(f" - {v['username']} on {v['repository']} ({v['repo_url']})")

    # Show overall outside_private_count as a flagged violation
    op_examples = violations.get("outside_private_examples", [])
    if op_examples:
        print(f"\nOutside collaborators on private repos (total): {len(op_examples)}")
        for v in op_examples[:10]:
            print(f" - {v['username']} on {v['repository']} ({v['repo_url']})")

    # Outside collaborators with MAINTAIN on public repos
    o_pub_maintain = violations.get("outside_public_maintain", [])
    if o_pub_maintain:
        print(f"\nOutside collaborators with MAINTAIN on public repos: {len(o_pub_maintain)}")
        for v in o_pub_maintain[:10]:
            print(f" - {v['username']} on {v['repository']} ({v['repo_url']})")

    o_any_admins = violations.get("outside_any_admins", [])
    if o_any_admins:
        print(f"\nOutside collaborators with ADMIN on any repo: {len(o_any_admins)} (showing up to 10)")
        for v in o_any_admins[:10]:
            print(f" - {v['username']} on {v['repository']} ({v['visibility']})")

    o_pub_write_many = violations.get("outside_write_many_public", [])
    if o_pub_write_many:
        print(f"\nOutside collaborators with write-access on >5 public repos: {len(o_pub_write_many)}")
        for v in o_pub_write_many[:10]:
            print(f" - {v['username']}: {v['write_count']} repos")

    users_admin_many = violations.get("users_admin_many_repos", [])
    if users_admin_many:
        print(f"\nUsers with ADMIN on >3 repos: {len(users_admin_many)}")
        for u in users_admin_many[:10]:
            print(f" - {u['username']}: {u['admin_count']} repos")

    users_write_many = violations.get("users_write_many_repos", [])
    if users_write_many:
        print(f"\nUsers with write-access on >10 repos: {len(users_write_many)}")
        for u in users_write_many[:10]:
            print(f" - {u['username']}: {u['write_count']} repos")


def print_team_report(rows: list[dict]) -> None:
    """
    Print the team access report as a formatted console table.

    Args:
        rows (list[dict]): Report rows produced by :func:`build_team_rows`.
    """
    if not rows:
        print("No teams with write access found.")
        return

    table_data = [[row["repository"], row["visibility"], row["team_name"], row["permission_level"]] for row in rows]
    headers = ["Repository", "Visibility", "Team", "Permission"]
    print("\n=== Team Access Report ===\n")
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    print(f"\nTotal entries : {len(rows)}")

    # Team-level policy checks
    violations = analyze_policy_violations([], team_rows=rows)
    teams_admin_many = violations.get("teams_admin_many_repos", [])
    if teams_admin_many:
        print("\n=== Potential Team Policy Violations ===")
        print(f"Teams with ADMIN on >5 repos: {len(teams_admin_many)}")
        for t in teams_admin_many[:20]:
            print(f" - {t['team_slug']}: admin on {t['admin_repo_count']} repos")


def save_to_csv(rows: list[dict], output_path: Path) -> None:
    """
    Persist report rows to a CSV file.

    Args:
        rows (list[dict]): Report rows (all keys must be identical).
        output_path (Path): Destination file path.
    """
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Report saved to: %s", output_path)


def analyze_policy_violations(rows: list[dict], team_rows: list[dict] | None = None) -> dict:
    """
    Analyze report rows for common policy violations and suspicious access patterns.

    Args:
        rows (list[dict]): Collaborator report rows.
        team_rows (list[dict] | None): Optional team report rows.

    Returns:
        dict: A dictionary summarising detected issues with lists for details.
    """
    violations: dict = {}

    # Outside collaborators with elevated privileges on private repos
    violations["outside_private_admins"] = [
        row
        for row in rows
        if row["is_outside_collaborator"] and row["visibility"] == "private" and row["permission_level"] == "admin"
    ]
    violations["outside_private_maintain"] = [
        row
        for row in rows
        if row["is_outside_collaborator"] and row["visibility"] == "private" and row["permission_level"] == "maintain"
    ]

    # Count of outside collaborators on private repos (useful summary metric)
    outside_private_entries = [row for row in rows if row["is_outside_collaborator"] and row["visibility"] == "private"]
    violations["outside_private_examples"] = outside_private_entries

    # Outside collaborators on many public repos with write access
    outside_write_counts: Counter = Counter()
    for row in rows:
        if row["is_outside_collaborator"] and row["permission_level"] in ("write", "maintain", "admin"):
            outside_write_counts[row["username"]] += 1

    violations["outside_write_many_public"] = [
        {"username": user, "write_count": count} for user, count in outside_write_counts.items() if count > 5
    ]

    # Outside collaborators with MAINTAIN on public repos (often suspicious)
    violations["outside_public_maintain"] = [
        row
        for row in rows
        if row["is_outside_collaborator"] and row["visibility"] == "public" and row["permission_level"] == "maintain"
    ]

    # Outside collaborators with admin on any repo
    violations["outside_any_admins"] = [
        row for row in rows if row["is_outside_collaborator"] and row["permission_level"] == "admin"
    ]

    # Users with admin on many repositories (suspicious if > 3)
    admin_counts: Counter = Counter()
    write_counts: Counter = Counter()
    for row in rows:
        write_counts[row["username"]] += 1
        if row["permission_level"] == "admin":
            admin_counts[row["username"]] += 1

    violations["users_admin_many_repos"] = [
        {"username": user, "admin_count": count} for user, count in admin_counts.items() if count > 3
    ]
    violations["users_write_many_repos"] = [
        {"username": user, "write_count": count} for user, count in write_counts.items() if count > 10
    ]

    # Team checks: teams with admin permission on many repos (suspicious if > 5)
    if team_rows:
        team_admin_counts: Counter = Counter()
        for t in team_rows:
            if t.get("permission_level") == "admin":
                team_admin_counts[t["team_slug"]] += 1

        violations["teams_admin_many_repos"] = [
            {"team_slug": slug, "admin_repo_count": cnt} for slug, cnt in team_admin_counts.items() if cnt > 5
        ]
    else:
        violations["teams_admin_many_repos"] = []

    return violations


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_arguments() -> argparse.Namespace:
    """
    Parse and validate command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Report all users/teams with write access across a GitHub organisation's "
            "repositories.  Highlights outside collaborators on private repositories."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Report all write-access entries across the organisation
  python github_access_report.py --org my-org

  # Only private repos, only outside collaborators
  python github_access_report.py --org my-org --private-only --outside-only

  # Include team access and save everything to CSV files
  python github_access_report.py --org my-org --include-teams \\
      --output collaborators.csv --teams-output teams.csv

  # Use an environment variable for the token
  export GITHUB_TOKEN=ghp_...
  python github_access_report.py --org my-org
""",
    )

    parser.add_argument(
        "--org",
        default=os.environ.get("GITHUB_ORG"),
        help="GitHub organisation login (e.g. 'my-company').",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("GITHUB_TOKEN"),
        help=(
            "GitHub personal access token with 'repo' and 'read:org' scopes. "
            "Defaults to the GITHUB_TOKEN environment variable."
        ),
    )
    parser.add_argument(
        "--private-only",
        action="store_true",
        help="Only report on private repositories.",
    )
    parser.add_argument(
        "--outside-only",
        action="store_true",
        help="Only report on outside collaborators (users who are not org members).",
    )
    parser.add_argument(
        "--include-teams",
        action="store_true",
        help="Also report which teams have write-or-higher access to each repository.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="FILE",
        help="Save the collaborator report to this CSV file.",
    )
    parser.add_argument(
        "--teams-output",
        type=Path,
        metavar="FILE",
        help="Save the team access report to this CSV file (implies --include-teams).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point: parse arguments, call the API, and render the report."""
    args = parse_arguments()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.token:
        logger.error("A GitHub token is required.  Provide --token or set the " "GITHUB_TOKEN environment variable.")
        sys.exit(1)

    include_teams = args.include_teams or bool(args.teams_output)

    client = GitHubClient(args.token)
    repos = get_org_repos(client, args.org)

    # --- Collaborator report ---
    collaborator_rows = build_collaborator_rows(
        client=client,
        org=args.org,
        repos=repos,
        private_only=args.private_only,
        outside_only=args.outside_only,
    )
    print_collaborator_report(collaborator_rows)

    if args.output:
        save_to_csv(collaborator_rows, args.output)

    # --- Team report (optional) ---
    if include_teams:
        team_rows = build_team_rows(
            client=client,
            org=args.org,
            repos=repos,
            private_only=args.private_only,
        )
        print_team_report(team_rows)

        if args.teams_output:
            save_to_csv(team_rows, args.teams_output)


if __name__ == "__main__":
    main()
