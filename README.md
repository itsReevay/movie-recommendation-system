# Movie Recommendation System

Recommends movies from rating patterns alone, with no genres or descriptions. It uses item-based collaborative filtering with K-Nearest Neighbors and cosine similarity on the MovieLens 100K dataset: 100,000 ratings from 943 users on 1,682 movies.

```
$ python recommender.py recommend "Star Wars" -n 5
Because you liked Star Wars (1977):
                          title  similarity
      Return of the Jedi (1983)      0.8845
 Raiders of the Lost Ark (1981)      0.7649
Empire Strikes Back, The (1980)      0.7498
               Toy Story (1995)      0.7346
          Godfather, The (1972)      0.6973
```

## Results

Tested on 20% of the ratings, which the model never saw during training.

| Model | RMSE | MAE |
|---|---|---|
| Always predict the average rating | 1.124 | 0.942 |
| Predict each movie's average | 1.022 | 0.815 |
| **Item-based KNN (k = 30)** | **0.911** | **0.714** |

The KNN model's RMSE is 19% lower than the simplest baseline.

![Error of each model on unseen ratings](images/results.png)

## How it works

1. **Build the matrix.** Each movie becomes a row of 943 user ratings. 93.7% of the cells are empty, because most people rate only a few movies.
2. **Rank similar movies.** Cosine similarity finds the movies whose rows point in the same direction.
3. **Predict ratings.** For a user and a movie, the model takes the 30 most similar movies that the user already rated and averages how far each rating was from that movie's own average.
4. **Choose k fairly.** The number of neighbours is chosen on validation data, so the test set is used only once.

## Run it

```
pip install -r requirements.txt
python recommender.py evaluate
python recommender.py recommend "Toy Story"
```

The dataset downloads by itself on the first run. For the full walkthrough with charts, open `MovieRecommendationSystem.ipynb` from this folder.

## Limits

- A new movie with no ratings has no neighbours, so it cannot be recommended.
- The ranking favours movies that many people rated.
- The ratings are from 1997 and 1998.

## About

Started as a team project of three for CPCS 331 (Artificial Intelligence I) at King Abdulaziz University, November 2025. In December 2026 I corrected the baseline, which had been rounded down to 3, and added the KNN evaluation.

The dataset is not included here because its license does not allow redistribution.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19. https://doi.org/10.1145/2827872
