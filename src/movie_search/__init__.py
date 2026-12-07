def __getattr__(name):
    if name == "MovieSearch":
        from .engine import MovieSearch
        return MovieSearch
    raise AttributeError(name)
