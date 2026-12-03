"""Prepare data for the Gurobi models."""
import argparse
from collections import defaultdict
import getpass
import pickle
from pathlib import Path
import utils

'''
Note: Allowing arrival in the same timestep as departure.
 Since the length of a timesteps is 60 seconds. '''

class Parameters:
    """
    Custom object to save all the sets and parameters needed.

    Attributes
    ----------
    A:  list[tuple[tuple[str|int, int],tuple[str|int, int]]
        List of all arcs
    A1: list[tuple[tuple[str, int],tuple[str, int]]
        List of trip arcs
    A2: list[tuple[tuple[str, int],tuple[str, int]]
        List of deadhead arcs
    A3: list[tuple[tuple[str, int],tuple[str, int]]
        List of pull-in/pull_out arcs
    A4: list[tuple[tuple[str, int],tuple[str, int]]
        List of layover arcs
    annotated_arcs: dict[tuple[str|int, str|int], list[dict[str, Any]]]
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

    Note 
    ----
    VSP and VRSP have slightly different sets and parameters. 
    """

    def __init__(self, data_root: Path, service_id: int|None, 
                 partition: int|None, t_duration: int = 60,
                  full_charge_t: int = 90, num_charge_pts: int = 2):
        """Prepare the sets and parameters fot the vsp."""
        self.data_root = data_root
        data = utils.load_data(data_root, partition)
        data = utils.filter_problem_set(data, service_id, partition)

        # Get a sample of trips for testing and set config params
        # Sample_trips is None if not test

        self.config = utils.set_config(
            data_root,
            data["stop_times"],
            t_duration,
            full_charge_t,
            num_charge_pts,
        )

        self.garages_df, self.stations_df, self.stops_df, self.stop_times_df,\
        self.trips_df = utils.prep_dataframes(data, self.config)


    def __call__(self, service_id: int|None, partition: int|None):
        """Allow instance to be called like a function."""
        # SET of vehicle types K
        self.K = ['BEB', 'ICEB']

        # SET of each vehicle type B[K]
        self.B = {
                    'BEB': [str(b) for b in list(range(0, 25))],
                    'ICEB': [str(b) for b in list(range(25, 275))]
            }

        # SET og bus garages G
        self.G = self.garages_df['garage_name'].astype(str).tolist()

        # SET of timesteps tau
        self.Tau = list(range(self.config.length_of_day))

        # Save the final timestep for reference
        self.T_max = self.Tau[-1]

        # SET of unique trip ids I
        self.Trips = self.trips_df['trip_id'].astype(str).tolist()

        # SEQUENCE of trip bus stops in order W
        self.W = self.stop_times_df.groupby('trip_id')['stop_id'].apply(list).\
            to_dict()

        # PARAMETER departure time of trip i - o_i
        self.o = self.trips_df['trip_start_time']\
            .rename(index=str).to_dict()

        # PARAMETER first stop in trip i - e_i
        self.e = self.trips_df['first_stop_id'].rename(index=str)\
            .to_dict()

        # PARAMETER last stop in trip i - f_i
        self.f = self.trips_df['last_stop_id'].rename(index=str)\
            .to_dict()

        # PARAMETER limit to battery state of charge
        self.soc_lb = 80
        self.soc_ub = 320

        # PARAMETER max buses that can be parked at garage g
        self.q = {g: 150 for g in self.G}

        # SETS of arcs
        reduced_deadhead_arcs, self.annotated_arcs = utils.get_arcs(
                                                            self.config,
                                                            self.garages_df,
                                                            self.stations_df,
                                                            self.stops_df,
                                                            self.trips_df)

        if partition is None and service_id is None:
            deadhead_save_path = self.data_root/'vsp_data'/ 'reduced_deadheads.pkl'
            if not deadhead_save_path.exists():
                with open(deadhead_save_path, "wb") as f:
                    pickle.dump(reduced_deadhead_arcs, f)

        # SETS of stations, bus stops, network locations and arcs
        # A1 - trip arcs
        # A2 - inter trip deadheads
        # A3 - pull in and pull out arcs
        # A4 - waiting and charging arcs
        self.U, self.L, self.N, self.A1, self.A2, self.A3, self.A4, self.A, \
        self.S = \
            utils.get_network_nodes(self.stations_df, self.stops_df,
                                    self.annotated_arcs,
                                    self.G,
                                    self.Tau)

        # Store all the trip starts to a dict
        self.trip_starts = defaultdict(list)
        for (n, m) in self.A1:
            self.trip_starts[n].append((n,m))

        # Store node's out-degree
        self.node_out_degree = defaultdict(int)
        for (n, m) in self.A:
            self.node_out_degree[n] += 1

        # SET of all chargers. use ** to merge dictionaries
        self.C = {s: list(range(10))
                  for s in self.S}

        # PARAMETER energy consumption per minute of driving
        # PARAMETER charging per minute of charging
        self.theta, self.mu = utils.get_charging_params(self.data_root, reduced_deadhead_arcs)
        self.save(self.data_root, service_id, partition)


    def save(self, data_root: Path, service_id: int|None, 
             partition: int|None):
        """Save the data object and osrm cache to pickle files."""
        if service_id is not None:
            p = data_root/'vsp_data'/f'{service_id}'
            if partition is not None:
                p = p/f'{service_id}_{partition}.pkl'
            else:
                p = p/f'{service_id}.pkl'
        else:
            p = data_root/'vsp_data'/'all.pkl'

        p.parent.mkdir(parents=True, exist_ok=True)

        with p.open('wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, data_root: Path, service_id: int, partition: int):
        """Load pickle file of vsp data."""
        p = data_root/'vsp_data'/f'{service_id}'/f'{service_id}_{partition}.pkl'

        if p.exists():
            with p.open('rb') as f:
                params = pickle.load(f)
                return params
        else:
            raise AssertionError("This dataset hasn't been created as yet")

if __name__ == "__main__":
    user = getpass.getuser()
    parser = argparse.ArgumentParser()

    parser.add_argument('--transit_agency',
                        type=str,
                        choices=['NJT', 'NFTA'],
                        help="Which transit agency is being studied?",
                        default='NJT')

    parser.add_argument('--service_id',
                        choices = [1, 2, 3, 4, 5, 6],
                        help='Filter data by service_id?',
                        default=None)
    
    parser.add_argument('--partition',
                        type=lambda i: None if i.lower() == 'none'
                        else i,
                        help='Decomposition data set',
                        default=None)

    parser.add_argument('--test',
                        type=lambda x: x.lower() == 'true',
                        help='Is this a test run?',
                        default=False)

    args = parser.parse_args()

    if args.partition is not None and args.service_id is None:
        parser.error("When 'service_id' is None, partition must be None also.")

    base_dir = Path(__file__).resolve().parent.parent
    njt_data_folder = Path(base_dir / f"{args.transit_agency}_Data")

    dataset = Parameters(data_root=njt_data_folder,
                         service_id=args.service_id,
                         partition=args.partition)
    dataset(service_id=args.service_id, partition =args.partition)
