# The Internet's Memory

**Wikipedia Attention Spike Prediction Engine**
CS4135 Data Science Technologies semester project, UMT Lahore

This is a work in progress. We have written the proposal, and the data collection, models and web app are still to be built. Anything marked "planned" below isn't done yet.

## What is this project about?

Sometimes a topic suddenly gets way more attention than usual. A company launches a big product, for example, and its Wikipedia page goes from 1,000 views a day to 5,000 a day, then drops back to normal a few days later. We call that jump an attention spike.

We're building a tool that looks at a tracked Wikipedia article and estimates how likely it is to have a spike in the next 7 days. It uses the article's recent pageviews and how much Hacker News has been talking about the topic.

One thing to be clear about: this only predicts Wikipedia attention. It doesn't predict social media virality, likes, shares or search volume.

## What exactly do we predict?

The target is called `attention_spike_next_7d`. We make the prediction at the end of day t, using only data up to that day (all dates are UTC).

- The baseline is the median of the article's daily views over the last 28 days (days t-27 to t).
- A day in the next 7 days counts as a spike day if its views are at least 3 times the baseline and at least 2,000.
- The label is 1 if there's at least one spike day in the next 7 days, otherwise 0.

The 3x and 2,000 numbers are our starting values. We might adjust them once after looking at the real data, and then we'll fix them and write the final values down before modelling.

## Where the data comes from

We use two sources and join them by topic and date.

1. **Wikimedia Pageviews API.** Daily views for each tracked English Wikipedia article (human traffic only), about 13 months per article. This gives us the target, the baseline and the Wikipedia features.
2. **Hacker News**, through the HN Search API by Algolia. For each topic we collect the story ID, publication time and which topic it matched. A story matches a topic if its title contains one of the topic's search terms as a whole phrase. We turn these into counts of matching stories in the last 24 and 72 hours.

We deliberately don't use Hacker News scores or comment counts. The APIs only give the current values, not what they were on an earlier date. Using today's score in an old row would leak future information into the model.

## Features

We start with 13 candidate features and will cut that down during feature selection.

- Wikipedia: `views_1d`, `views_3d`, `views_7d`, `avg_7d`, `avg_28d`, `growth_1d`, `growth_7d`, `days_since_last_spike`
- Calendar: `day_of_week`, `is_weekend`, `month`
- Hacker News: `hn_stories_24h`, `hn_stories_72h`

## How we plan to build it

- Clean the data (data types, duplicates, article titles, days with zero views) and explain each decision in the notebooks.
- Do EDA, including IQR or Z-score outlier checks, Matplotlib/Seaborn charts and at least one interactive Plotly chart.
- Select features by removing near-constant and highly correlated ones and comparing feature importance.
- Train Logistic Regression, Random Forest and Gradient Boosting, tune them with time-based cross-validation, and compare results before and after tuning.
- Compare two ways of treating count features (raw counts with scaling versus a log transform with scaling) and pick the winner from the results.
- Split by time, never randomly: about 9 months for training, 1.5 for validation and 1.5 for testing. Because each label looks 7 days ahead, we drop 7 days at each split boundary so labels never use pageviews from the next period.
- Measure precision, recall, F1 and PR-AUC. Plain accuracy would be misleading because spikes should be rare. We'll also compare against two simple baselines: always predicting "no spike", and predicting "spike" if there was one in the last 7 days.

## Folder structure (planned)

```
collectors/   scripts that collect Wikipedia and Hacker News data
notebooks/    cleaning, EDA and modelling notebooks
data/         raw and clean datasets
app/          FastAPI backend and React frontend
```

## How to run it

Not ready yet. We'll add the steps here once the collectors and app exist.

## The app (planned)

A FastAPI backend with a React frontend. You pick a topic from the list we track and see the chance of a spike in the next 7 days, a chart of its recent pageviews, the main signals behind the prediction, and a note on the data sources and the model's limits. It only works for topics we've actually collected, not for any random topic.

## Data and policies

We only use official APIs and we don't scrape web pages. For Wikimedia we send a descriptive User-Agent with contact details and make requests one at a time. For Hacker News we send requests slowly and stay well under Algolia's limit of 10,000 requests per hour. We don't bypass logins, CAPTCHAs or paywalls.

We don't store personal data. Hacker News author names are dropped, story titles aren't stored, and we don't track articles about individual people.

We last checked the API policies on: [2026-12-12]

Data credit: Wikimedia, Hacker News and Algolia.

## Limitations

- Lots of Wikipedia spikes come from sudden events like accidents, with no warning beforehand, so some spikes can't be predicted.
- The model learns from about a year of data on technology topics, so it may not work well on other kinds of topics or catch seasonal patterns.
- Hacker News counts are a weak, incomplete signal and can have matching mistakes. Deleted stories aren't available.
- Bot traffic that gets counted as human can create fake spikes.
- The spike thresholds are our own choice and the test period is short, so results will be uncertain.

## Team

- Muhammad Hasnaat (999): frontend, deployment help, and the data collection and integration pipeline
- Muhammad Ahmed (976): data collection and cleaning, FastAPI backend
- Hafsa Imran Butt (984): EDA, building, tuning and testing the models

Everyone commits from their own GitHub account.