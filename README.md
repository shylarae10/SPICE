Seismic Wiggle Plotter

The Seismic Wiggle Plotter is an interactive application that plots an ObsPy stream and allows the user to manually pick first arrivals of traces. It has multiple functionalities, including:

1. Plot individual and/or stacked traces.
2. Pick first arrivals. Save figure of trace lineup plot and selected travel times as a CSV file.
3. Rescale y-axis of travel time to start at first arrival time from source location.
4. Fit a polynomial to points (not recommended but quick approach).
5. Display seismic-derived traveltime on trace lineup plot.

The following section provides information on how to call the main method, trace_lineup_plot.

    trace_lineup_plot(stream, outfile=None, stackedchannel=None, newchannel=None,
                            scale_factor=1.0, input_points=None, input_csv=None, traveltime_df=None):

        stream - Obspy stream of traces
        outfile - filename to save CSV clicked points and seismic wiggle figure
        stackedchannel - name of channel of stacked traces (e.g. 'GPZS')
        channel - name of channel to display in black (e.g. 'GPZ')
        scale_factor - scaling factor for traces to fit in trace lineup plot
        input_points - tuples list of (distance_km, travel_time_s) or (distance_km, offset_m, travel_time_s, station)
        input_csv - path to load CSV file with seismic-derived traveltime points with column format, (distance_km, travel_time_s) or (distance_km, offset_m, travel_time_s, station)
        traveltime_df - pandas dataframe of seismic-derived traveltimes to input_points or input_csv

Example run:

```
from seismic_wiggle_plotter import SeismicWigglePlotter

plotter = SeismicWigglePlotter()
outfile = '/figures/stacked-tracelineup-plot-channelGPZ.png'

""" Tuples column format (distance_km, offset_m, travel_time_s, station)
where each row represents a station or trace in ObsPy stream, stacked_traces """
points_list = [[0.0, 0.0, 0.081, 0],
 [0.009, 9.0, 0.091, 1],
 [0.02, 20.0, 0.099, 2],
 [0.025, 25.0, 0.101, 3],
 [0.04, 40.0, 0.106, 4],
 [0.05, 50.0, 0.11, 5]]

""" Initialise traveltime dataframe with required columns """
traveltime_df = pd.DataFrame(columns=['xmodel (m)', 'ttmodel (ms)'])

points_df = plotter.trace_lineup_plot(
    stacked_traces,
    outfile=outfile,
    stackedchannel='GPZ',
    channel=None,
    scale_factor=1.0,
    input_points=points_list,
    input_csv=None,
    traveltime_df=traveltime_df
)
```
