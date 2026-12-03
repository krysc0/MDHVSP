"""Separate the x hr work day into 1.5 hour time segments."""
from collections import defaultdict
from pathlib import Path
import pickle
from Code.prepare_data import parameters

class sub_parameters():
    """Decompose dataset across time.
    
    Attributes
    ----------
    A:  list[tuple[tuple[str|int, int],tuple[str|int, int]]
        Set of all arcs
    A1: list[tuple[tuple[str, int],tuple[str, int]]
        Set of trip arcs
    A2: list[tuple[tuple[str, int],tuple[str, int]]
        Set of deadhead arcs
    A3: list[tuple[tuple[str, int],tuple[str, int]]
        Set of pull-in/pull_out arcs
    A4: list[tuple[tuple[str, int],tuple[str, int]]
        Set of layover arcs
    Annotated_arcs: dict[tuple[str|int, str|int], list[dict[str, Any]]]
        Details about each arc in the network
        Inner dict keys are 'type', 'trip_id' or 'trip_sequence', 'time_window'
            'distance' and 'duration'
    B:  dict[str, list[str]]
        Map bus type to a list of bus_ids
    C:  dict[str|int, int]
        Map charging station to id for each charging station there
    e: dict[str, int]
        Maps trip id to first stop in trip 
    f: dict[str, int]
        Maps trip id to last stop in trip 
    G: list[str]
        List of garages
    K: list[str]
        List of bus types
    L: list[str|int]
        List of locations in the network (includes garages)
    N: list[tuple[str|int, int]]
        List of nodes in the network (location, time)
    o: dict[str, int]
        Maps trip id to departure time of trip 
    q: dict[str, int]
        Maps each garage to its capacity
    S: list[str|int]
        List of locations that have charging stations (incl. stops and garages)
    Tau: list[int]
        List of timesteps
    Trips: list[str]
        List of all trip_ids
    T_max: int
    
    """

    def __init__(self, params: parameters, i: int, time_intervals: list):
        """
        Create a sub-parameters object for a specific time interval.
        
        Parameters
        ----------
        params : parameters
            The parameters object containing the full original problem_set.
        i : int
            The index of the current time interval being processed.
        time_intervals : list
            List the start of each time interval defining the decomposition.
        """
        self.params = params
        self.num_intervals = len(time_intervals) - 1

        self.curr_start = time_intervals[i - 1]
        self.next_start = time_intervals[i]
        self.curr_end = time_intervals[i + 1]

        # REQUIRES THAT THERE ARE NO TRIPS BETWEEN t=0 and t=time_horizon/2
        A1 = self.split_data(params.A1, self.next_start)
        A2 = self.split_data(params.A2, self.curr_start)
        A3 = self.split_data(params.A3, self.curr_start)
        A4 = self.split_data(params.A4, self.curr_start)

        self.fix_unreachable_trips()

        # Intervals overlap by one timestep
        self.Tau = list(range(self.curr_start, self.curr_end + 1))
        A = A1 | A2 | A3 | A4

        self.source = ('source', self.curr_start)
        self.sink = ('sink', self.curr_end)
        A = self.add_flow_conservation_arcs(A)

        self.A1 = self.sort_arcs(A1)
        self.A2 = self.sort_arcs(A2)
        self.A3 = self.sort_arcs(A3)
        self.A4 = self.sort_arcs(A4)
        self.A = self.sort_arcs(A)

        self.N = self.get_nodes()
        self.A.extend([(self.sink, self.source)])


    def __getattr__(self, name):
        """
        Fallback attribute lookup delegating to the parent params instance.

        Parameters
        ----------
        name: str
            The name of the attribute being accessed.

        Returns
        -------
        The value of the attribute from self.params.

        Raises
        ------
        AttributeError: If the attribute is not found on self.params
            either.
        
        Note
        ----
        Used composition (has a) instead of class inheritance (is a)
        """
        if name == "params":
            raise AttributeError("params")

        return getattr(self.params, name)

    def split_data(self, arc_set: list, start: int)->set[tuple[tuple[str|int, int], tuple[str|int, int]]]:
        """Reduce sets of nodes and arcs according to the time horizon."""
        A = set()
        for arc in arc_set:
            (l, t), (k, d) = arc
            if t >= start and t < self.curr_end:
                A.add(arc)

        return A

    def fix_unreachable_trips(self):
        """It's in the name."""
        # TBD if this will be useful
        '''
        trip_starts = defaultdict(list)
        for (n, m) in self.params.A1:
            trip_starts[n].append((n,m))

        # Remove pull_outs that are for trips not in this interval
        for a in self.A3:
            (l, _), (k, d) = a
            if l in self.G:
                if (k, d) not in trip_starts:
                    self.A3.remove(a)
        '''

        # Add pull-out arcs for every trip in this time interval.
        pull_out_ends = defaultdict(list)
        for (n, m) in self.params.A3:
            pull_out_ends[m].append((n, m))

        a3 = set(self.A3)
        for (u, v) in self.A1:
            if u in pull_out_ends:
                pull_outs = pull_out_ends[u]
                a3.update(pull_outs)
        self.A3 = a3

        # Add deadhead arcs for every trip in this time interval.
        deadhead_ends = defaultdict(list)
        for (n, m) in self.params.A2:
            deadhead_ends[m].append((n,m))

        a2 = set(self.A2)
        for (u, v) in self.A1:
            if u in deadhead_ends:
                deadheads = deadhead_ends[u]
                a2.update(deadheads)
        self.A2 = a2

        return 0

    def add_flow_conservation_arcs(self, A: set):
        """Add arcs from source node and to sink node.

        Note
        ----
        Restricts bus to go from source strictly to a garage
        Allows final arc to be mid-completion
        """
        a = list(A)

        A.update(
            (self.source, (l, t))
            for ((l, t), __) in a
            if l in self.G
            if t <= self.curr_start
        )

        # If you add an arc before the current
        # then you need to add arcs from the current all the way back to source
        A.update(
            ((k, d) , self.sink)
            for _, (k, d) in a
            if d >= self.curr_end
            )

        return A

    def sort_arcs(self, arc_set: set)\
        ->list[tuple[tuple[str|int, int], tuple[str|int, int]]]:
        """Sort Arcs in order of ascending start_time and ascending end time."""
        a = sorted(arc_set, key=lambda x: (x[0][1], x[1][1]))

        return a


    def get_nodes(self)->list[tuple[str|int, int]]:
        """Get all the nodes from the arc set."""
        N = set()

        for (l, t), (k, d) in self.A:
            N.add((l,t))
            N.add((k,d))

        N = sorted(N, key=lambda x: x[1])
        
        return N

    def save(self, data_root: Path, i: int)->str:
        r"""Save the data object to pickle file.
        
        Parameters
        ----------
        data_root : Path
            /{transit_agency}_data/vsp_data/{service_id}
        """
        save_path = data_root/f'subproblem_{i}.pkl'
        save_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with save_path.open('wb') as f:
                pickle.dump(self, f)
        except FileExistsError:
            pass

        return f'subproblem_{i}.pkl'

    @classmethod
    def load(cls, load_path: Path)->object|None:
        """Load pickle file of vsp data.

        Parameters
        ----------
        load_path : Path
            /{transit_agency}_data/vsp_data/{service_id}/{idx}_i.pkl
        """
        try:
            with load_path.open('rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            return None
