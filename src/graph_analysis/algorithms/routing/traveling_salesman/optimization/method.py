from enum import Enum


class TourOptimizationMethod(Enum):
    """
    Algorithm that orders the stops of a tour.

    Attributes
    ----------
    LOCAL_SEARCH : TourOptimizationMethod
        Iterated local search. Finds a short tour quickly for up to thousands of stops, without
        proof that it is the shortest. The default.
    INTEGER_PROGRAM : TourOptimizationMethod
        Integer program with subtour elimination, solved by HiGHS. Proves the tour optimal.
        Around a hundred stops take seconds, and two hundred can take minutes.
    """

    LOCAL_SEARCH = "local_search"
    INTEGER_PROGRAM = "integer_program"
