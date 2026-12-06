import csv
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"
SEEDS_FILE = BASE_DIR / "seed_terms.txt"
CSV_FILE = BASE_DIR / "roblox_games.csv"
IDS_FILE = BASE_DIR / "universe_ids.txt"

GAME_DETAILS_URL = "https://games.roblox.com/v1/games"
SEARCH_URL = "https://apis.roblox.com/search-api/omni-search"
SORTS_URL = "https://apis.roblox.com/explore-api/v1/get-sorts"
SORT_CONTENT_URL = "https://apis.roblox.com/explore-api/v1/get-sort-content"
AGE_URL = "https://apis.roblox.com/experience-guidelines-service/v1beta1/multi-age-recommendation"

FIELDS = [
    "universe_id",
    "place_id",
    "name",
    "creator",
    "creator_id",
    "creator_type",
    "active_players",
    "total_visits",
    "created",
    "updated",
    "maturity_level",
    "genre",
    "max_players",
    "description",
]


def load_config():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_seed_terms():
    terms = []
    with open(SEEDS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                terms.append(line)
    return terms


def load_existing_ids():
    ids = set()

    if IDS_FILE.exists():
        with open(IDS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.isdigit():
                    ids.add(int(line))

    if CSV_FILE.exists():
        with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                value = row.get("universe_id", "")
                if value.isdigit():
                    ids.add(int(value))

    return ids


def save_ids(ids):
    with open(IDS_FILE, "w", encoding="utf-8") as f:
        for universe_id in sorted(ids):
            f.write(str(universe_id) + "\n")


def make_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "RobloxMLDatasetCollector/1.0",
        "Accept": "application/json",
    })
    return session


def get_json(session, url, params=None, config=None, method="GET", json_body=None):
    retries = config["request_retries"]
    timeout = config["request_timeout_seconds"]
    delay = config["request_delay_seconds"]

    for attempt in range(retries + 1):
        try:
            if method == "POST":
                response = session.post(
                    url,
                    params=params,
                    json=json_body,
                    timeout=timeout,
                )
            else:
                response = session.get(
                    url,
                    params=params,
                    timeout=timeout,
                )

            if response.status_code == 200:
                return response.json()

            if response.status_code in (429, 500, 502, 503, 504):
                wait = max(delay * (2 ** attempt), 1)
                print(
                    f"    HTTP {response.status_code}; "
                    f"waiting {wait:.1f}s before retry..."
                )
                time.sleep(wait)
                continue

            print(f"    HTTP {response.status_code}: {response.text[:300]}")
            return None

        except requests.RequestException as error:
            if attempt == retries:
                print(f"    Request failed: {error}")
                return None

            wait = max(delay * (2 ** attempt), 1)
            print(f"    Request error; waiting {wait:.1f}s...")
            time.sleep(wait)

    return None


def recursively_find_universe_ids(value):
    """
    Search an arbitrary JSON response for universe IDs.

    Roblox's search/explore APIs are not documented as stable public
    data schemas, so this is deliberately more tolerant than looking
    for one exact nested key.
    """
    found = set()

    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()

            if normalized in {
                "universeid",
                "universe_id",
                "universeids",
                "universe_ids",
            }:
                if isinstance(child, int):
                    found.add(child)
                elif isinstance(child, str) and child.isdigit():
                    found.add(int(child))
                elif isinstance(child, list):
                    for item in child:
                        if isinstance(item, int):
                            found.add(item)
                        elif isinstance(item, str) and item.isdigit():
                            found.add(int(item))

            found.update(recursively_find_universe_ids(child))

    elif isinstance(value, list):
        for item in value:
            found.update(recursively_find_universe_ids(item))

    return found


def discover_from_search(session, terms, target, config, universe_ids):
    print("\n=== SEARCH DISCOVERY ===")

    for number, term in enumerate(terms, start=1):
        if len(universe_ids) >= target:
            break

        print(f"[{number}/{len(terms)}] Searching: {term}")

        session_id = str(uuid.uuid4())
        page_token = None
        pages = 0

        while pages < config["max_search_pages_per_term"]:
            params = {
                "searchQuery": term,
                "sessionId": session_id,
                "pageType": "all",
            }

            if page_token:
                params["pageToken"] = page_token

            data = get_json(
                session,
                SEARCH_URL,
                params=params,
                config=config,
            )

            if not data:
                break

            found = recursively_find_universe_ids(data)
            before = len(universe_ids)
            universe_ids.update(found)
            added = len(universe_ids) - before

            pages += 1
            print(
                f"    page {pages}: +{added} new IDs "
                f"(total {len(universe_ids)}/{target})"
            )

            page_token = data.get("nextPageToken")

            if not page_token or not found:
                break

            time.sleep(config["request_delay_seconds"])

    return universe_ids


def discover_from_sorts(session, target, config, universe_ids):
    print("\n=== DISCOVER/CHARTS DISCOVERY ===")

    session_id = str(uuid.uuid4())

    params = {
        "sessionId": session_id,
        "device": "computer",
        "country": "all",
    }

    data = get_json(
        session,
        SORTS_URL,
        params=params,
        config=config,
    )

    if not data:
        print("Could not retrieve Roblox chart categories.")
        return universe_ids

    sorts = data.get("sorts", [])

    if not sorts:
        print("No sort categories were returned.")
        return universe_ids

    print(f"Found {len(sorts)} chart categories.")

    for sort_number, sort in enumerate(sorts, start=1):
        if len(universe_ids) >= target:
            break

        sort_id = (
            sort.get("sortId")
            or sort.get("token")
            or sort.get("id")
        )

        sort_name = (
            sort.get("sortDisplayName")
            or sort.get("name")
            or sort_id
            or "unknown"
        )

        if not sort_id:
            continue

        print(f"[{sort_number}/{len(sorts)}] {sort_name}")

        params = {
            "sessionId": session_id,
            "sortId": sort_id,
            "device": "computer",
            "country": "all",
            "maxRows": config["sort_max_rows"],
        }

        content = get_json(
            session,
            SORT_CONTENT_URL,
            params=params,
            config=config,
        )

        if content:
            found = recursively_find_universe_ids(content)
            before = len(universe_ids)
            universe_ids.update(found)
            added = len(universe_ids) - before

            print(
                f"    +{added} new IDs "
                f"(total {len(universe_ids)}/{target})"
            )

        time.sleep(config["request_delay_seconds"])

    return universe_ids


def fetch_game_details(session, universe_ids, config):
    """
    Fetch game details in batches. The public endpoint accepts a list
    of universe IDs and returns details for the requested universes.
    """
    results = []

    batch_size = config["details_batch_size"]
    ids = list(universe_ids)

    print("\n=== GAME DETAILS ===")
    print(f"Fetching details for {len(ids):,} universes...")

    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]

        params = {
            "universeIds": ",".join(str(x) for x in batch)
        }

        data = get_json(
            session,
            GAME_DETAILS_URL,
            params=params,
            config=config,
        )

        if data and isinstance(data.get("data"), list):
            results.extend(data["data"])

        done = min(start + batch_size, len(ids))
        print(f"    {done:,}/{len(ids):,}")

        time.sleep(config["request_delay_seconds"])

    return results


def extract_age_labels(data):
    """
    The age-recommendation service returns a mapping keyed by universe ID.
    Because this endpoint is not documented as a stable public API, this
    function tolerates a few possible response shapes.
    """
    output = {}

    if not isinstance(data, dict):
        return output

    mapping = data.get("ageRecommendationDetailsByUniverse")

    if isinstance(mapping, dict):
        for universe_id, details in mapping.items():
            if not isinstance(details, dict):
                continue

            label = (
                details.get("displayName")
                or details.get("ageRecommendation")
                or details.get("ageRecommendationDisplayName")
                or details.get("ageRecommendationType")
            )

            if label:
                output[str(universe_id)] = label

    return output


def fetch_maturity(session, universe_ids, config):
    results = {}
    ids = list(universe_ids)

    if not config["collect_maturity"]:
        return results

    print("\n=== MATURITY / AGE RECOMMENDATIONS ===")

    batch_size = config["maturity_batch_size"]

    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]

        body = {
            "universeIds": batch
        }

        data = get_json(
            session,
            AGE_URL,
            config=config,
            method="POST",
            json_body=body,
        )

        if data:
            results.update(extract_age_labels(data))

        done = min(start + batch_size, len(ids))
        print(f"    {done:,}/{len(ids):,}")

        time.sleep(config["request_delay_seconds"])

    return results


def normalize_game(game, maturity):
    creator = game.get("creator") or {}

    universe_id = game.get("id")

    return {
        "universe_id": universe_id,
        "place_id": game.get("rootPlaceId"),
        "name": game.get("name"),
        "creator": creator.get("name"),
        "creator_id": creator.get("id"),
        "creator_type": creator.get("type"),
        "active_players": game.get("playing"),
        "total_visits": game.get("visits"),
        "created": game.get("created"),
        "updated": game.get("updated"),
        "maturity_level": maturity.get(str(universe_id), ""),
        "genre": game.get("genre"),
        "max_players": game.get("maxPlayers"),
        "description": game.get("description"),
    }


def write_csv(rows):
    file_exists = CSV_FILE.exists()

    existing_ids = set()

    if file_exists:
        with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                value = row.get("universe_id", "")
                if value.isdigit():
                    existing_ids.add(int(value))

    new_rows = [
        row for row in rows
        if isinstance(row.get("universe_id"), int)
        and row["universe_id"] not in existing_ids
    ]

    if not new_rows:
        print("No new rows to write.")
        return 0

    with open(
        CSV_FILE,
        "a",
        encoding="utf-8",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if not file_exists:
            writer.writeheader()

        writer.writerows(new_rows)

    return len(new_rows)


def main():
    config = load_config()

    target = int(config["target_games"])

    existing_ids = load_existing_ids()

    print("Roblox ML Dataset Collector")
    print("============================")
    print(f"Existing IDs: {len(existing_ids):,}")
    print(f"Target:       {target:,}")

    session = make_session()

    # Discover from Roblox charts first.
    if config["use_explore_api"]:
        discover_from_sorts(
            session,
            target,
            config,
            existing_ids,
        )

    # Search many different terms to expand beyond the chart results.
    if len(existing_ids) < target and config["use_search_api"]:
        terms = load_seed_terms()

        discover_from_search(
            session,
            terms,
            target,
            config,
            existing_ids,
        )

    save_ids(existing_ids)

    print(f"\nDiscovered {len(existing_ids):,} unique universe IDs.")

    if len(existing_ids) < target:
        print(
            f"WARNING: only {len(existing_ids):,} IDs were discovered. "
            f"The script will collect those now."
        )

    # Fetch details for IDs not already present in the CSV.
    csv_ids = load_existing_ids()
    ids_to_fetch = existing_ids - csv_ids

    # The CSV IDs are included by load_existing_ids(), so discover IDs
    # separately from the CSV by reading universe_ids.txt.
    ids_to_fetch = set()

    with open(IDS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip().isdigit():
                ids_to_fetch.add(int(line.strip()))

    # Avoid fetching rows that are already in the CSV.
    existing_csv_ids = set()
    if CSV_FILE.exists():
        with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                value = row.get("universe_id", "")
                if value.isdigit():
                    existing_csv_ids.add(int(value))

    ids_to_fetch -= existing_csv_ids

    if not ids_to_fetch:
        print("All discovered games are already in the CSV.")
        return

    details = fetch_game_details(
        session,
        ids_to_fetch,
        config,
    )

    maturity = fetch_maturity(
        session,
        [game.get("id") for game in details if game.get("id")],
        config,
    )

    rows = [
        normalize_game(game, maturity)
        for game in details
    ]

    written = write_csv(rows)

    print("\n============================")
    print(f"New rows written: {written:,}")

    final_count = 0

    if CSV_FILE.exists():
        with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            final_count = sum(1 for _ in reader)

    print(f"CSV total rows:   {final_count:,}")
    print(f"CSV file:         {CSV_FILE}")
    print("============================")

    if final_count < target:
        print(
            "\nRun the collector again later to discover more games. "
            "The existing CSV and ID list are preserved."
        )
    else:
        print("\nTarget reached.")


if __name__ == "__main__":
    main()
