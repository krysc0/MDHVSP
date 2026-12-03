"""Visualize some results."""
import argparse
import getpass
import io
import json
from PIL import Image
#------------------
import pandas as pd
from pathlib import Path
from plotly import graph_objects as go
from plotly import subplots
#------------------------
from Code.prepare_data import parameters

class visualizer():
    """Use this object to keep track of the colors."""

    def __init__(self, data_root: Path, service_id: int, partition: int):
        with open(str(data_root / 'colors.json'), 'w') as file:
            self.colors = json.load(file)

        """Show bus routes with a dropdownmenu."""
        self.params = parameters.load(data_root = data_root,
                                      service_id = service_id,
                                      partition = partition)

        self.data_root = data_root / 'vsp_data'/ f'{args.service_id}'

        bus_routes = self.retrieve_routes()
        fig = self.build_interactive_figure(bus_routes)
        fig.show(renderer="browser")
        fig.write_html(self.data_root / "route_timelines.html",
                       include_plotlyjs="cdn", full_html=True)

        self.export_gif(bus_routes)

        """Dual axis plot: solve time."""
        performance_df = self.retrieve_performance_results()
        fig = self.build_plot(performance_df)
        fig.show(renderer="png")
        fig.write_image(self.data_root / "performance.png")


    def retrieve_routes(self):
        """Get the file with the saved bus_routes."""
        with open(self.data_root / 'bus_routes.json', 'r') as file:
            bus_routes = json.load( file)

        # Sort buses in numerical order
        bus_routes = dict(sorted(bus_routes.items()))

        # Remove duplicate nodes
        for bus, route in bus_routes.items():
            new_route = []
            skip = False
            for i, n in enumerate(route[:-1]):
                if skip:
                    skip = False
                    continue
                if n == route[i-1]:
                    skip = True
                    continue
                # Remove node duplicates at the start of the new interval
                new_route.append(n)
            bus_routes[bus] = new_route

        return bus_routes

    def retrieve_performance_results(self):
        """Get the file with the performance results."""
        df = pd.read_csv(self.data_root / 'performance_results.csv')
        return df

    def sort_locations(self, route):
        """Consistent y-axis list across all buses."""
        locs = {str(l) for l, _ in route}
        return sorted(locs, reverse= True)

    def build_bus_traces(self, bus, route):
        """Plot lines and markers for each bus_route."""
        traces = []
    
        locations = [str(n[0]) for n in route]
        timesteps = [n[1] for n in route]
    
        for i, n in enumerate(route[:-1]):
            m = route[i + 1]
            a = (tuple(n), tuple(m))
            color = self.colors['dark_gray']
            if a in self.params.A1:
                color = self.colors['light_blue']
            if a in self.params.A4 and bus in self.params.B['BEB']:
                color = self.colors['teal']
    
            # Add a separate line for each arc
            # (necessary because of color changes)
            traces.append(go.Scatter(
                x= [n[1], m[1]], # time
                y= [n[0], m[0]], # locations,
                mode='lines',
                line=dict(color=color, width=3),
                hoverinfo='skip',
                showlegend=False
            ))
    
        traces.append(go.Scatter(
            x= timesteps, # time
            y= locations, # locations,
            mode='markers',
            marker=dict(size=10, color=self.colors['dark_gray']),
            textposition='top center',
            hovertemplate='(%{y}, %{x})<extra></extra>',
            showlegend=False,
        ))

        return traces

    def build_interactive_figure(self, bus_routes):
        """Add all bus routes to the same graph with a dropdown to select."""
        # plotly figure is a list of traces stored in fig.data
        fig = go.Figure()

        buses = list(bus_routes.keys())

        # get index range of each bus' data
        trace_ranges = {}
        for b in buses:
            start = len(fig.data)
            for tr in self.build_bus_traces(b, bus_routes[b]):
                fig.add_trace(tr)
            stop = len(fig.data)
            trace_ranges[b] = (start, stop)
     
        # Legend-only dummy traces
        # always visible regardless of dropdown selection
        legend_traces_start = len(fig.data)
        fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode='lines',
            line=dict(color=self.colors['dark_gray'], width=3),
            name='Deadhead'))
        
        fig.add_trace(go.Scatter(
            x=[None], 
            y=[None], 
            mode='lines',
            line=dict(color=self.colors['light_blue'], width=3),
            name='Trips'))
        
        fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode='lines',
            line=dict(color=self.colors['teal'], width=3),
            name='Charging'))

        total_traces = len(fig.data)
     
        # first vehicle and legend traces are visible initially.
        # visibile = False otherwise
        start, stop = trace_ranges[buses[0]]
        for i, tr in enumerate(fig.data):
            tr.visible = (start <= i < stop) or (i >= legend_traces_start)
     
        # One dropdown button per vehicle
        # builds a boolean visibility mask for all traces
        buttons = []
        for b in buses:
            start, end = trace_ranges[b]
            visible_mask = [
                (start <= i < end) or (i >= legend_traces_start)
                for i in range(total_traces)]
            
            buttons.append(dict(
                label=b,
                method='update',
                args=[
                    {'visible': visible_mask},
                    {'title.text': f'Route Timeline — Bus {b}',
                     'yaxis.categoryarray': self.sort_locations(bus_routes[b]),
                     'yaxis.categoryorder': 'array'}]))

        fig.update_layout(
            title=dict(text = f'Route Timeline — Bus {buses[0]}',
                       x =0.5, xanchor='center',
                       y =0.95, yanchor='top'),
            xaxis_title='Timestep',
            yaxis_title='Location',
            xaxis=dict(dtick=60,
                       tickmode='linear',
                       range=[0, self.params.T_max]),
            yaxis=dict(categoryorder='array',
                      categoryarray=self.sort_locations(bus_routes[buses[0]])),
            template='plotly_white',
            plot_bgcolor=self.colors['light_gray'],
            font=dict(family='Helvetica',
                      size=14,
                      color='black'),
            width = 1200,
            height= 675,
            margin=dict(t=120),
            updatemenus=[dict(type='dropdown',
                              direction='down',
                              x=1.0, xanchor='right',
                              y=0.95, yanchor='top',
                              buttons=buttons,
                              showactive=True,
                              pad=dict(t=5, r=10),
                              bgcolor='white',
                              bordercolor='lightgray',
                              borderwidth=1,
                              font=dict(size=13))]
        )
        return fig

    def export_gif(self, bus_routes: dict, duration_ms: int = 1200,
                   width: int = 1000, height: int=600):
        """Create a gif for the ppt."""
        frames = []
        locs = {str(l) for route in bus_routes.values() for l, _ in route}
        locs =  sorted(locs, reverse= True)
        save_path = self.data_root / 'route_timelines.gif'

        for b, route in bus_routes.items():
            frame_fig = go.Figure(data=self.build_bus_traces(b, route))
            frame_fig.update_layout(
                title=f"Route Timeline — {b}",
                xaxis_title="Timestep",
                yaxis_title="Location",
                xaxis=dict(dtick=60,
                           tickmode="linear",
                           range=[0, self.params.T_max]),
                yaxis=dict(categoryorder="array", categoryarray=locs),
                template="plotly_white",
                width=width,
                height=height,
            )
            png_bytes = frame_fig.to_image(format="png",
                                           width=width,
                                           height=height,
                                           scale=2)
            frames.append(Image.open(io.BytesIO(png_bytes)))
     
        frames[0].save(
            save_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,  # loop forever
        )

        return 0

    def build_plot(self, performance_df: pd.DataFrame):
        """Dual axis plot: solve time."""
        fig = subplots.make_subplots(specs=[[{"secondary_y": True}]])
    
        # Runtime as bars (primary y-axis)
        fig.add_trace(
            go.Bar(
                x=performance_df['iteration'],
                y=performance_df['n_trips'],
                name='Task count',
                marker_color= self.colors['turquoise'],
                opacity=0.7,
            ),
            secondary_y=False,
        )
    
        # Task count as a line (secondary y-axis)
        fig.add_trace(
            go.Scatter(
                x=performance_df['iteration'],
                y=performance_df['runtime_s'],
                name='Solve time (s)',
                mode='lines+markers',
                line=dict(color=self.colors['green'], width=2),
                marker=dict(size=5),
            ),
            secondary_y=True,
        )
    
        fig.update_layout(
            title='Solve time vs. task load per iteration',
            xaxis_title="Iteration",
            template= "plotly_white",
            legend=dict(orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1),
                        bargap=0.15,
        )
        fig.update_yaxes(title_text="Solve time (s)", secondary_y=False)
        fig.update_yaxes(title_text="# of trips", secondary_y=True)

        return fig



if __name__ == "__main__":
    user = getpass.getuser()

    parser = argparse.ArgumentParser()
    parser.add_argument('--path',
                        type=str,
                        help='Path to the Data root directory',
                        default=rf'C:\\Users\\{user}\\Documents\\'
                        'GitHub\\Dissertation')

    parser.add_argument('--transit_agency',
                        type=str,
                        choices=['NJT', 'NFTA'],
                        default='NFTA')

    parser.add_argument('--service_id',
                        type=int,
                        choices=[1, 5, 6],
                        help='Which of the three data sets are needed?',
                        default=6)

    args = parser.parse_args()
    data_root = Path(args.path) / f'{args.transit_agency}_Data'

    visualizer(data_root, args.service_id)



