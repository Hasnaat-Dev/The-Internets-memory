
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests


PROJECT_DIR = Path(__file__).resolve().parent.parent

TOPICS_FILE = PROJECT_DIR / "collectors" / "topics.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "raw" / "hackernews_stories.csv"

API_URL = "https://hn.algolia.com/api/v1/search_by_date"

HEADERS = {
    "User-Agent": "InternetsMemoryStudentProject/1.0"
}


def fetch_stories(topic, start_timestamp, end_timestamp):
    params = {
        "query": topic.replace("_", " "),
        "tags": "story",
        "numericFilters": (
            f"created_at_i>={start_timestamp},"
            f"created_at_i<{end_timestamp}"
        ),
        "hitsPerPage": 100,
        "page": 0
    }

    for attempt in range(5):
        try:
            response = requests.get(
                API_URL,
                params=params,
                headers=HEADERS,
                timeout=30
            )

            if response.status_code == 429:
                wait_time = 10 * (attempt + 1)
                print(f"  Rate limited. Waiting {wait_time} seconds...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            return response.json().get("hits", [])

        except requests.RequestException as error:
            print(f"  Attempt {attempt + 1} failed: {error}")
            time.sleep(5 * (attempt + 1))

    print(f"  Failed to collect topic: {topic}")
    return []


def collect_hackernews():
    topics = pd.read_csv(TOPICS_FILE)
    articles = topics["article_title"].dropna().tolist()

    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=365)

    start_timestamp = int(start_date.timestamp())
    end_timestamp = int(end_date.timestamp())

    all_stories = []

    print(f"Searching Hacker News for {len(articles)} topics...")
    print("Date range: Last 365 days")

    for topic in articles:
        print(f"\nSearching: {topic}")

        hits = fetch_stories(
            topic,
            start_timestamp,
            end_timestamp
        )

        for story in hits:
            all_stories.append({
                "story_id": story.get("objectID"),
                "search_topic": topic,
                "title": story.get("title"),
                "url": story.get("url"),
                "author": story.get("author"),
                "created_at": story.get("created_at"),
                "points": story.get("points"),
                "num_comments": story.get("num_comments")
            })

        print(f"  Retrieved {len(hits)} stories.")

        time.sleep(1)

    if not all_stories:
        print("No Hacker News stories collected.")
        return

    df = pd.DataFrame(all_stories)

    # Remove duplicate stories found under multiple topics
    df = df.drop_duplicates(subset=["story_id"])

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nHacker News collection completed!")
    print(f"Total unique stories: {len(df)}")
    print(f"Saved file: {OUTPUT_FILE}")


if __name__ == "__main__":
    collect_hackernews()
