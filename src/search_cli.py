from pathlib import Path
from time import perf_counter

from movie_search import MovieSearch


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    with MovieSearch(root) as engine:
        while True:
            query = input("query (empty to exit): ").strip()
            if not query:
                break
            start = perf_counter()
            results = engine.search(query, k=10)
            print("search ms:", round((perf_counter() - start) * 1000, 2))
            for movie in results:
                print(movie["rank"], movie["title"], movie["year"], "id:", movie["doc_id"])
                print(movie["description"][:300])
