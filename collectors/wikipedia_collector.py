
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests


PROJECT_DIR = Path(__file__).resolve().parent.parent
TOPICS_FILE = PROJECT_DIR / "collectors" / "topics.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "raw" / "wikipedia_pageviews.csv"

API_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/"
    "per-article/en.wikipedia.org/all-access/user/{article}/daily/{start}/{end}"
)

HEADERS = {
    "User-Agent": "InternetsMemoryStudentProject/1.0 (academic project)"
}


def fetch_article(article, start, end):
    encoded_article = quote(article, safe="")
    url = API_URL.format(
        article=encoded_article,
        start=start,
        end=end
    )

    for attempt in range(5):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                timeout=30
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_time = (
                    int(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 10 * (attempt + 1)
                )

                print(f"  Rate limited. Waiting {wait_time} seconds...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            return response.json().get("items", [])

        except requests.RequestException as error:
            print(f"  Attempt {attempt + 1} failed: {error}")
            time.sleep(5 * (attempt + 1))

    print(f"  Failed after 5 attempts: {article}")
    return []


def collect_pageviews():
    topics = pd.read_csv(TOPICS_FILE)
    articles = topics["article_title"].dropna().tolist()

    end_date = date.today()
    start_date = end_date - timedelta(days=365)

    start = start_date.strftime("%Y%m%d") + "00"
    end = end_date.strftime("%Y%m%d") + "00"

    all_data = []

    print(f"Collecting data for {len(articles)} articles...")

    for article in articles:
        print(f"Collecting: {article}")

        results = fetch_article(article, start, end)

        for item in results:
            all_data.append({
                "article_title": article,
                "date": item["timestamp"][:8],
                "views": item["views"]
            })

        print(f"  Retrieved {len(results)} records.")

        # Slow down requests to avoid rate limiting
        time.sleep(2)

    if not all_data:
        print("No data collected.")
        return

    df = pd.DataFrame(all_data)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCollection completed!")
    print(f"Total records: {len(df)}")
    print(f"Articles collected: {df['article_title'].nunique()}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    collect_pageviews()
