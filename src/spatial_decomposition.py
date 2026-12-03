"""Use letters to indentify the decomposed spatial datasets."""
# add garages to the plot of the partition
# change edge weights
import argparse
from collections import defaultdict
import getpass
import json
import networkx as nx
from networkx.algorithms import community
import pandas as pd
from pathlib import Path
from plotly import graph_objects as go
from plotly import subplots
import plotly.colors as colors
from rich.progress import track
from prepare_data import parameters
import utils

class partitioning():
    """Partition the graph yea.
    
    Notes
    -----
    service_id = 1 has 9962 trips , best resolution 0.003, k = 3
                = 2 has 7228 trips, best resolution 0.003, k = 3
                = 3 has 15919 trips # of partitions 3
    """

    def __init__(self, data_root: Path, service_id: int = 3):
        with open(str(data_root / 'colors.json'), 'r') as file:
            self.colors = json.load(file)

        self.service_id = service_id

        params = parameters(data_root = data_root,
                    service_id = service_id,
                    partition = None)

        print(f"No. of nodes = {len(params.stops_df)}")
        print(f"No. of trips = {len(params.trips_df)}")
        print(f"No. of routes = "
              f"{len(params.trips_df['route_id'].unique())}")

        groups_df, pairs_df, trips_df = self.build_groups_df(params)

        L = self.build_line_graph(pairs_df, trips_df)
        trips_df, res = self.partition_graph(L, params.stops_df, trips_df)
        trips_df = trips_df.drop(columns=['group_id'])
        
        save_data_root = data_root / 'spatial_decomposition'
        fig = self.plot_partitioned_graph(res, params.stops_df,
                                          trips_df, False)
        fig.write_html(save_data_root / f"space_decomp_{service_id}.html",
                       include_plotlyjs="cdn", full_html=True)

        fig.show(renderer='png')
        fig.write_image(save_data_root / 
                        f'spatial_decomposition_{service_id}.png')

        path = data_root / 'filtered_data' / 'partitioned_trips.pkl'
        if path.exists():
            pt_trips_df = pd.read_pickle(path)
            trips_df = trips_df.set_index('trip_id')
            pt_trips_df = pt_trips_df.set_index('trip_id')

            # adds new keys, fills gaps
            pt_trips_df = trips_df.combine_first(pt_trips_df)

            pt_trips_df = pt_trips_df.reset_index()
            pt_trips_df.to_pickle(path)
        else:
            trips_df.to_pickle(path)

    def get_first_matches(self, arriving_arcs: dict, departing_arcs: dict,
                          all_deadhead_arcs: dict):
        """Excerpt from utils.deadhead_reduction."""
        deadhead_first_matches = defaultdict(list)
        compatible = defaultdict(list)

        for n, arriving_trips in track(arriving_arcs.items(),
                                      total=len(arriving_arcs),
                                      description='1st stage reduction'):
            for arriving_n in arriving_trips: # for each trip arriving at n
                for m, departing_trips in departing_arcs.items():
                    if n != m:
                        deadhead = all_deadhead_arcs[(n,m)][0]
                    else:
                        deadhead = {
                            'type': 'deadhead',
                            'distance': 0,
                            'duration': 0
                        }

                    first_match, compatible = \
                        utils.first_stage_reduction(deadhead, arriving_n,
                                              departing_trips, compatible)
                    if first_match:
                        deadhead_first_matches[(n,m)].append(first_match)

        return deadhead_first_matches


    def build_groups_df(self, params: parameters):
        """Prepare df to compare trip groups.

        Notes
        -----
            trip groups_df have the same first and last stop and 
            travel the same distance on the same route
        """
        # Excerpt copied from utils.get_arcs
        trip_arcs = utils.get_trip_arcs(params.trips_df)
        arriving_arcs, departing_arcs = utils.arrivals_n_departures(
            params.config, params.trips_df, trip_arcs)

        all_deadhead_arcs = utils.get_all_deadheads(params.config,
                                                    params.stops_df)

        first_matches = self.get_first_matches(arriving_arcs, departing_arcs,
                                               all_deadhead_arcs)
        # each node in the line graph represents trips with certain attributes
        # in common
        group_attributes = ['route_id']

        # 1. Give each group an id
        trips_df = params.trips_df.copy()
        trips_df['group_id'] = trips_df.groupby(
                                        group_attributes).ngroup()

        keep_cols = ['group_id', 'route_id',
                     'first_stop_id', 'last_stop_id', 
                     'first_stop_lat', 'first_stop_lon',
                     'last_stop_lat', 'last_stop_lon']

        # Choose 1 trip to represent each group
        groups_df = (
            trips_df.sort_values('dist_traveled', ascending=False)
            .drop_duplicates(subset=group_attributes)
            .reset_index(drop=True)
        )

        groups_df = groups_df[keep_cols]

        # WEIGHT 1 - # of compatible trips
        pairs_df = groups_df.merge(groups_df,
                                   how="cross",
                                   suffixes=("_a", "_b"))

        # Drop pairs where group is paired with itself
        pairs_df = pairs_df[pairs_df['group_id_a'] \
                            != pairs_df['group_id_b']].copy()

        '''
        # If end stop and start stop is the same then deadhead duration = 0
        # if not use the osrm shortest path duration
        keys = zip(pairs_df['last_stop_id'],
                   pairs_df['first_stop_id'])

        # mask for the rows with the same stop
        same_stop = pairs_df['last_stop_id_a']\
            .eq(pairs_df['first_stop_id_b'])\
            .tolist()


        pairs_df['dh_duration'] = [0 if same_stop
                                   else all_deadhead_arcs[key][0]['duration']
                                   for same_stop, key in
                                   zip(same_stop, keys)]
                                
        trip_ends = {gid: np.asarray(g['trip_end_time'])
                     for gid, g in trips_df.groupby('group_id')}
        
        trip_starts = {gid: np.asarray(g['trip_start_time'])
                     for gid, g in trips_df.groupby('group_id')}

        # sum of compatible trips
        pairs_df['weight'] = [np.count_nonzero(trip_ends[a][:, None]
                                               + duration + 30
                                               > trip_starts[b][None, :])
                              for a, b, duration in
                              zip(pairs_df['group_id_a'],
                                  pairs_df['group_id_b'],
                                  pairs_df['dh_duration'])]
        '''

        # WEIGHT2 - # of first matches
        # if first match of a trip in route a is a trip in route
        keep_cols=['trip_id', 'first_stop_id', 'last_stop_id', 'group_id']
        lookup_df = trips_df.copy()[keep_cols]

        seq_df = pd.DataFrame(
                [(n, m, fm['trip_sequence'][0], fm['trip_sequence'][1])
                 for (n, m), matches in first_matches.items()
                 for fm in matches],
                columns=['last_stop_id', 'first_stop_id',
                         'trip_id_a', 'trip_id_b'],
                )

        a = lookup_df[['trip_id', 'last_stop_id', 'group_id']].rename(
            columns={'group_id':'group_id_a', 'trip_id': 'trip_id_a'})

        b = lookup_df[['trip_id', 'first_stop_id', 'group_id']].rename(
            columns={'group_id':'group_id_b', 'trip_id': 'trip_id_b'})

        matches = (seq_df
                   .merge(a, on=['last_stop_id', 'trip_id_a'])
                   .merge(b, on=['first_stop_id', 'trip_id_b']))

        
        matches = matches[matches['group_id_a'] != matches['group_id_b']]

        weights = (matches
          .groupby(["group_id_a", "group_id_b"])["trip_id_a"]
          .sum()
          .rename("weight")
          .reset_index())

        pairs_df = (pairs_df.merge(weights,
                                   on=["group_id_a", "group_id_b"],
                                   how="left")
                                    .fillna({"weight": 0})
                                    .astype({"weight": int}))

        return groups_df, pairs_df, trips_df


    def build_line_graph(self, pairs_df: pd.DataFrame,
                         trips_df: pd.DataFrame):
        """Build graph for partition with nodes = a set of trips."""
        G = nx.Graph()
        edge_weights = defaultdict(int)
        for _, row in pairs_df.iterrows():
            n = int(row['group_id_a'])
            m = int(row['group_id_b'])

            # Sort the node ids
            n, m = min(n, m), max(n, m)

            edge_weights[n , m] += row['weight']

        for group_id, _ in trips_df.groupby('group_id'):
            G.add_node(int(group_id))

        for (n, m), weight in edge_weights.items():
            # edges are weighted by the number of compatible trip
            # pairs in the groups
            if weight > 0:
                G.add_edge(n, m, weight=weight)

        return G

    def partition_graph(self, G: nx.Graph, stops_df: pd.DataFrame,
                        trips_df: pd.DataFrame):
        """Partition the graph."""
        analysis_results=[]
        partition_balance={}
        partition_results={}
        for res in [0.002, 0.005, 0.0075, 0.01]:
            res = 1 + res
            # actual partioning
            communities = community.louvain_communities(G, weight="weight",
                                                        resolution=res,
                                                        seed=42)

            node_to_comm = {node: int(set_i)
                            for set_i, nodeset in enumerate(communities)
                            for node in nodeset}

            weighted_edge_cuts = sum(d.get('weight', 1)
                                    for u, v, d in G.edges(data=True)
                                    if node_to_comm[u] != node_to_comm[v])

            partition_df = pd.DataFrame([{'group_id': node,
                                         'partition': set_i}
                                         for node, set_i in\
                                             node_to_comm.items()])

            partitioned_trips_df = trips_df.merge(partition_df,
                                      on='group_id',
                                      how='left')
    
            partitioned_trips_df['partition'] =\
                partitioned_trips_df['partition'].astype('Int64')

            trips_in_partitions = (partitioned_trips_df
                .groupby('partition')['trip_id']
                .apply(list).to_dict())

            len_partitions={}
            for k,v in trips_in_partitions.items():
                len_partitions[int(k)] = len(v)

            partition_balance[res] = len_partitions

            analysis_results.append(
                {'res': res,
                 'k': len(communities),
                 'weighted_edge_cuts': weighted_edge_cuts})

            partition_results[res] = partitioned_trips_df

            #self.plot_partitioned_graph(res, stops_df, partitioned_trips_df)

        results_df = pd.DataFrame(analysis_results)
        self.sensitivity_analysis(results_df, partition_balance)
        # breakpoint() # Choose value of res
        res = 1.002

        return partition_results[res], res

    def sensitivity_analysis(self, results_df: pd.DataFrame,
                             partition_balance: dict):
        """Plot graph to see how quality changes with num partitions."""
        fig = subplots.make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            subplot_titles=("Trips per partition vs. res",
                            "Weighted edge cuts vs. res"),
            vertical_spacing=0.12
        )

        partition_idx = list(
            dict.fromkeys(int(i) for test in partition_balance.values()
                            for i in test))

        for i in partition_idx:
            x_outer = [res for res, test in partition_balance.items()
                       if i in test]
            x_inner = [i] * len(x_outer)
            y = [partition_balance[res][i] for res in x_outer]
            fig.add_bar(name=i, x=[x_outer, x_inner], y=y, row=1, col=1)

        fig.add_trace(
            go.Scatter(
                x=results_df['res'], y=results_df['weighted_edge_cuts'],
                mode='lines+markers', name='Weighted edge cuts',
                line=dict(color=self.colors['dark_blue'])
            ),
            row = 2, col= 1
        )

        fig.update_xaxes(title_text='Resolution',
                         zeroline=False,
                         row=2,
                         col=1)
        fig.update_xaxes(title_text='Partition',
                         type='multicategory',
                         zeroline=False,
                         row=1,
                         col=1)
        fig.update_yaxes(title_text='Numer of trips in partition',
                         row=1,
                         col=1)
        fig.update_yaxes(title_text='Weighted edge cuts',
                         row=2,
                         col=1)
        
        fig.update_layout(
            title='Partition quality vs. resolution',
            height=700,
            showlegend=False,
            barmode='overlay'
        )
        
        fig.show(renderer='browser')

        return 0

    def plot_partitioned_graph(self, res: float, stops_df: pd.DataFrame,
                               trips_df: pd.DataFrame,
                               show: bool = True):
        """Compare partition graphs for 3 service id."""
        palette = colors.qualitative.Plotly

        fig = go.Figure()

        # add the bus stops
        fig.add_trace(
            go.Scatter(
            x = list(stops_df['stop_lon']),
            y = list(stops_df['stop_lat']),
            mode = 'markers',
            name = 'Trip endpoints',
            marker=dict(size=12, color=self.colors['dark_gray']),
            hovertext=list(stops_df['stop_id']),
            hovertemplate='%{hovertext}: (%{x}, %{y})<extra></extra>',
        ))

        # --- build trip lines ---
        for partition, g in trips_df.groupby('partition'):
            color = palette[int(partition) % len(palette)]
            x = [v for f, l in zip(g['first_stop_lon'], g['last_stop_lon']) 
                 for v in (f, l, None)]
            y = [v for f, l in zip(g['first_stop_lat'], g['last_stop_lat']) 
                 for v in (f, l, None)]

            trips = g['trip_id'].to_list()
            hover = "Trips:" + " ".join(str(t) for t in trips) \
                + f"Route: {g['route_id']}"

            # Lines
            fig.add_trace(
                go.Scatter(
                x= x,
                y= y,
                mode='lines',
                name=str(partition),
                text=hover,
                hoverinfo='text',
                marker=dict(size=12, color=color))
            )

        fig.update_layout(
        title=f'Louvain Communities, Service id {self.service_id}',
        showlegend=True,
        xaxis=dict(title='Longitude', 
                   showgrid=False, 
                   zeroline=False),
        yaxis=dict(title='Latitude', 
                   showgrid=False, 
                   zeroline=False, 
                   scaleanchor='x', 
                   scaleratio=1),
        hovermode='closest',
        margin=dict(l=20, r=20, t=50, b=20)
        )

        if show:
            fig.show(renderer='browser')
        return fig

if __name__ == "__main__":

    data_root = Path('NJT_Data')
    partitioning(data_root = data_root)