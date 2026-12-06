import csv
import time
import os
import requests


INPUT_FILE = "universe_ids.txt"
OUTPUT_FILE = "roblox_games_new.csv"

API_URL = "https://games.roblox.com/v1/games"
VOTES_API_URL = "https://games.roblox.com/v1/games/votes"
UNIVERSE_API_URL = "https://apis.roblox.com/cloud/v2/universes"

BATCH_SIZE = 25
REQUEST_DELAY = 0.2

# Get Roblox Open Cloud API key
# The key should NOT be written directly into this file.
API_KEY = os.getenv("ROBLOX_API_KEY")


# Columns in the CSV
FIELDS = [
    "universe_id",
    "name",
    "description",
    "creator",
    "active_players",
    "total_visits",
    "server_size",
    "favorites",
    "up_votes",
    "down_votes",
    "rating",
    "created",
    "updated",
    "maturity_level",
    "vc_enabled",
    "genre"
]


def load_universe_ids():
    """Read universe IDs from universe_ids.txt."""

    universe_ids = []

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if line.isdigit():
                universe_ids.append(int(line))

    # Remove duplicate IDs
    universe_ids = list(set(universe_ids))

    return universe_ids


def load_existing_ids():
    """Find games that are already in the CSV."""

    existing_ids = set()

    try:

        with open(
            OUTPUT_FILE,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                universe_id = row.get("universe_id")

                if universe_id and universe_id.isdigit():

                    existing_ids.add(
                        int(universe_id)
                    )

    except FileNotFoundError:

        pass

    return existing_ids


def get_game_data(universe_ids):
    """Get basic game information from Roblox."""

    params = {
        "universeIds": ",".join(
            str(universe_id)
            for universe_id in universe_ids
        )
    }

    max_retries = 5

    for attempt in range(max_retries):

        try:

            response = requests.get(
                API_URL,
                params=params,
                timeout=30
            )

            # Successful request
            if response.status_code == 200:

                data = response.json()

                return data.get(
                    "data",
                    []
                )


            # Rate limited
            elif response.status_code == 429:

                retry_after = response.headers.get(
                    "Retry-After"
                )

                if retry_after:

                    wait_time = float(
                        retry_after
                    )

                else:

                    wait_time = 5 * (
                        2 ** attempt
                    )

                print(
                    "Games API rate limited."
                )

                print(
                    "Waiting",
                    wait_time,
                    "seconds..."
                )

                time.sleep(
                    wait_time
                )


            # Temporary server errors
            elif response.status_code in (
                500,
                502,
                503,
                504
            ):

                wait_time = 5 * (
                    2 ** attempt
                )

                print(
                    "Roblox server error:",
                    response.status_code
                )

                print(
                    "Waiting",
                    wait_time,
                    "seconds..."
                )

                time.sleep(
                    wait_time
                )


            else:

                print(
                    "Game request failed:",
                    response.status_code
                )

                print(
                    response.text[:500]
                )

                return []


        except requests.RequestException as error:

            wait_time = 5 * (
                2 ** attempt
            )

            print(
                "Game request error:",
                error
            )

            print(
                "Waiting",
                wait_time,
                "seconds..."
            )

            time.sleep(
                wait_time
            )


    print(
        "Giving up on this game batch after",
        max_retries,
        "attempts."
    )

    return []


def get_game_votes(universe_ids):
    """
    Get vote information for a batch of games.

    Returns a list containing vote information.
    """

    params = {
        "universeIds": ",".join(
            str(universe_id)
            for universe_id in universe_ids
        )
    }

    max_retries = 5

    for attempt in range(max_retries):

        try:

            response = requests.get(
                VOTES_API_URL,
                params=params,
                timeout=30
            )

            # Successful request
            if response.status_code == 200:

                data = response.json()

                return data.get(
                    "data",
                    []
                )


            # Rate limited
            elif response.status_code == 429:

                retry_after = response.headers.get(
                    "Retry-After"
                )

                if retry_after:

                    wait_time = float(
                        retry_after
                    )

                else:

                    wait_time = 5 * (
                        2 ** attempt
                    )

                print(
                    "Votes API rate limited."
                )

                print(
                    "Waiting",
                    wait_time,
                    "seconds..."
                )

                time.sleep(
                    wait_time
                )


            # Temporary server errors
            elif response.status_code in (
                500,
                502,
                503,
                504
            ):

                wait_time = 5 * (
                    2 ** attempt
                )

                print(
                    "Votes API server error:",
                    response.status_code
                )

                print(
                    "Waiting",
                    wait_time,
                    "seconds..."
                )

                time.sleep(
                    wait_time
                )


            else:

                print(
                    "Vote request failed:",
                    response.status_code
                )

                print(
                    response.text[:500]
                )

                return []


        except requests.RequestException as error:

            wait_time = 5 * (
                2 ** attempt
            )

            print(
                "Vote request error:",
                error
            )

            print(
                "Waiting",
                wait_time,
                "seconds..."
            )

            time.sleep(
                wait_time
            )


    print(
        "Giving up on vote request after",
        max_retries,
        "attempts."
    )

    return []


def get_universe_settings(universe_id):
    """
    Get maturity level and voice chat status
    from the Roblox Open Cloud Universe API.
    """

    if not API_KEY:

        print(
            "ROBLOX_API_KEY environment variable not found."
        )

        return {
            "maturity_level": "",
            "vc_enabled": ""
        }

    url = (
        f"{UNIVERSE_API_URL}/{universe_id}"
    )

    headers = {
        "x-api-key": API_KEY
    }

    max_retries = 5

    for attempt in range(max_retries):

        try:

            response = requests.get(
                url,
                headers=headers,
                timeout=30
            )

            # Successful request
            if response.status_code == 200:

                data = response.json()

                return {
                    "maturity_level": data.get(
                        "ageRating",
                        ""
                    ),

                    "vc_enabled": data.get(
                        "voiceChatEnabled",
                        ""
                    )
                }


            # Rate limited
            elif response.status_code == 429:

                retry_after = response.headers.get(
                    "Retry-After"
                )

                if retry_after:

                    wait_time = float(
                        retry_after
                    )

                else:

                    wait_time = 5 * (
                        2 ** attempt
                    )

                print(
                    "Open Cloud rate limited."
                )

                print(
                    "Waiting",
                    wait_time,
                    "seconds..."
                )

                time.sleep(
                    wait_time
                )


            # Temporary server errors
            elif response.status_code in (
                500,
                502,
                503,
                504
            ):

                wait_time = 5 * (
                    2 ** attempt
                )

                print(
                    "Open Cloud server error:",
                    response.status_code
                )

                print(
                    "Waiting",
                    wait_time,
                    "seconds..."
                )

                time.sleep(
                    wait_time
                )


            # Authentication or permission error
            elif response.status_code in (
                401,
                403
            ):

                print(
                    "Open Cloud authentication/"
                    "permission error:",
                    response.status_code
                )

                print(
                    response.text[:500]
                )

                return {
                    "maturity_level": "",
                    "vc_enabled": ""
                }


            else:

                print(
                    "Open Cloud request failed:",
                    response.status_code
                )

                print(
                    response.text[:500]
                )

                return {
                    "maturity_level": "",
                    "vc_enabled": ""
                }


        except requests.RequestException as error:

            wait_time = 5 * (
                2 ** attempt
            )

            print(
                "Open Cloud request error:",
                error
            )

            print(
                "Waiting",
                wait_time,
                "seconds..."
            )

            time.sleep(
                wait_time
            )


    print(
        "Giving up on universe",
        universe_id
    )

    return {
        "maturity_level": "",
        "vc_enabled": ""
    }


def extract_game(
    game,
    universe_settings,
    vote_data
):
    """Extract the fields we want from one Roblox game."""

    creator = game.get(
        "creator",
        {}
    )

    # Get votes
    up_votes = vote_data.get(
        "upVotes",
        0
    )

    down_votes = vote_data.get(
        "downVotes",
        0
    )

    # Calculate percentage rating
    total_votes = (
        up_votes +
        down_votes
    )

    if total_votes > 0:

        rating = (
            up_votes /
            total_votes
        ) * 100

    else:

        rating = ""

    return {

        "universe_id": game.get(
            "id"
        ),

        "name": game.get(
            "name"
        ),

        "description": game.get(
            "description",
        ),

        "creator": creator.get(
            "name"
        ),

        "active_players": game.get(
            "playing"
        ),

        "total_visits": game.get(
            "visits"
        ),

        "server_size": game.get(
            "maxPlayers"
        ),

        "favorites": game.get(
            "favoritedCount"
        ),

        "up_votes": up_votes,

        "down_votes": down_votes,

        "rating": rating,

        "created": game.get(
            "created"
        ),

        "updated": game.get(
            "updated"
        ),

        "maturity_level": universe_settings.get(
            "maturity_level",
            ""
        ),

        "vc_enabled": universe_settings.get(
            "vc_enabled",
            ""
        ),

        "genre": game.get(
            "genre"
        )
    }


def save_games(games):
    """Add new games to the CSV."""

    file_exists = False

    try:

        with open(
            OUTPUT_FILE,
            "r",
            encoding="utf-8"
        ):

            file_exists = True

    except FileNotFoundError:

        file_exists = False

    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        if not file_exists:

            writer.writeheader()

        writer.writerows(
            games
        )


def main():

    print(
        "Loading universe IDs..."
    )

    universe_ids = load_universe_ids()

    print(
        "Found",
        len(universe_ids),
        "unique universe IDs."
    )

    if len(universe_ids) == 0:

        print(
            "No universe IDs found."
        )

        return

    # Check API key
    if not API_KEY:

        print()
        print(
            "ERROR:"
        )

        print(
            "ROBLOX_API_KEY is not set."
        )

        print()
        print(
            "PowerShell:"
        )

        print(
            '$env:ROBLOX_API_KEY="YOUR_API_KEY_HERE"'
        )

        print()

        return

    # Find IDs that have already been collected
    existing_ids = load_existing_ids()

    print(
        "Already collected:",
        len(existing_ids)
    )

    ids_to_collect = []

    for universe_id in universe_ids:

        if universe_id not in existing_ids:

            ids_to_collect.append(
                universe_id
            )

    print(
        "Remaining:",
        len(ids_to_collect)
    )

    if len(ids_to_collect) == 0:

        print(
            "Everything has already been collected."
        )

        return

    total_collected = 0

    # Process IDs in batches
    for start in range(
        0,
        len(ids_to_collect),
        BATCH_SIZE
    ):

        batch = ids_to_collect[
            start:start + BATCH_SIZE
        ]

        print()

        print(
            "Collecting",
            start + 1,
            "to",
            min(
                start + BATCH_SIZE,
                len(ids_to_collect)
            ),
            "of",
            len(ids_to_collect)
        )

        # ---------------------------------
        # Get normal game information
        # ---------------------------------

        games = get_game_data(
            batch
        )

        # ---------------------------------
        # Get votes for the entire batch
        # ---------------------------------

        votes = get_game_votes(
            batch
        )

        # Convert vote list into dictionary
        votes_by_id = {}

        for vote in votes:

            universe_id = vote.get(
                "id"
            )

            if universe_id is not None:

                votes_by_id[
                    universe_id
                ] = vote

        rows = []

        # ---------------------------------
        # Process each game
        # ---------------------------------

        for game in games:

            universe_id = game.get(
                "id"
            )

            print(
                "  Getting settings for",
                universe_id
            )

            # Get maturity + VC
            universe_settings = (
                get_universe_settings(
                    universe_id
                )
            )

            # Get vote information
            vote_data = votes_by_id.get(
                universe_id,
                {}
            )

            # Build CSV row
            row = extract_game(
                game,
                universe_settings,
                vote_data
            )

            rows.append(
                row
            )

            # Delay between Open Cloud requests
            time.sleep(
                REQUEST_DELAY
            )

        # Save batch
        if rows:

            save_games(
                rows
            )

            total_collected += len(
                rows
            )

            print(
                "  Saved",
                len(rows),
                "games."
            )

        else:

            print(
                "  No games returned."
            )

        # Delay before next batch
        time.sleep(
            REQUEST_DELAY
        )

    print()
    print(
        "Finished!"
    )

    print(
        "New games collected:",
        total_collected
    )


if __name__ == "__main__":

    main()