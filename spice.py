#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 19 16:45:53 2025

@author: shylakupis
"""

from obspy.signal.detrend import polynomial
from obspy import Stream 
                                    
from scipy.signal import find_peaks, correlate, find_peaks, hilbert, butter, filtfilt
from scipy.stats import zscore

import pandas as pd
idx = pd.IndexSlice
import os
import numpy as np

from IPython import get_ipython
get_ipython().run_line_magic('matplotlib', 'qt')

import inversion
import spicey_plotter
import pykonal_plotter
import matplotlib.pyplot as plt
import pyproj
import geopy
import geopy.distance # uses Vincenty distance, for some reason need to call geopy.distance seperately to find geopy.distance 

class spice:
    """
    A comprehensive class for processing seismic data including shot extraction,
    filtering, rotation, peak detection, and various utility functions.
    """
    
    def __init__(self):
        """Initialize the SeismicDataProcessor class."""
        pass
    

    def append_to_multiindex(self, index, new_tuple):
        """
        Function to append a new tuple to the MultiIndex. Do not use lists
        
        Parameters:
        -----------
        index : pandas MultiIndex 
            MultiIndex for pandas DataFrame
        new_tuple : tuple
            Tuple to create multi-indexed column for pandas DataFrame
            
        Returns:
        -----------
        pandas MultiIndex 
            New MultiIndex as tuple using the updated list
        """  
        
        # List to tuples and then you can append to list 
        tuples_list = list(index)
        tuples_list.append(new_tuple)
        
        # Recreating a new MultiIndex as tuple using the updated list
        return pd.MultiIndex.from_tuples(sorted(tuples_list))


    def create_dir(self):
        """
        Create directory structure 
        
        Parameters:
        -----------
        None 
        
        Returns:
        -----------
                    
        """  

        # Create directory structure
        directory_list = ["figures/processed/"]
        for directory in directory_list:
            path = self.outpath + directory
            if not os.path.exists(path):
                os.makedirs(path)     
                
                
    def funfilter(self, offset):
        """
        Determines high- and low-pass frequency filters based on source-receiver 
        offset spacing 
        
        Parameters:
        -----------
        offset : float
            Source-receiver offset spacing 
            
        Returns:
        -----------
        self.freqfilters : list
            High- and low-pass frequency filters
        self.freqtypes : list
            Labels for high- and low-pass frequency filters            
        """          
        
        # High- and low-pass filters (Sampling rate / 2 is Nyquist frequency)
        self.freqtypes = ['highpass','lowpass']
        
        if offset>200: # source-receiver offset in m 
            self.freqfilters = [2, 150]
            
        else:
            self.freqfilters = [2, 200]
                        
        return self.freqfilters, self.freqtypes
    
    
    def RotateStream(self, stream, tilt_angle=0):  
        """
        Pre-process seismic data. Correct for sensor tilt. Apply high- and low-
        pass frequency filters. Combine 3C channels into new seismic waveform. 
        
        Parameters:
        -----------
        stream : ObsPy stream 
            Collection of seismic trace(s)
        channellist : list
            List of 3C channels used
        tilt_angle : float, optional
            Correct seismic waveform for sensor tilt if angle is provided
        
        Returns:
        -----------
        stream : ObsPy stream 
            Updated collection of processed seismic trace(s) with new channel
        """
    
        # Extract data from each channel and apply bandpass filter 
        for tr in stream:
            for freqfilter,freqtype in zip(self.freqfilters, self.freqtypes):
                # Filter to remove frequencies
                tr.filter(freqtype, freq=freqfilter)  
    
        ztr = stream.select(channel='GPZ')[0].data
        inlinetr = stream.select(channel='GPN')[0].data
        
        # Rotate channels to correct for sensor tilt  
        tilt_angle = np.deg2rad(tilt_angle)
        L = (np.cos(tilt_angle)*ztr) + (np.sin(tilt_angle)*inlinetr)
        Q = -(np.sin(tilt_angle)*ztr) + (np.cos(tilt_angle)*inlinetr)
          
        # Update each channel
        stream.select(channel='GPZ')[0].data = L 
        stream.select(channel='GPN')[0].data = Q                             
    
        # Copy metadata from one of the channels
        new_stream = stream.copy()
        new_trace = stream[0].copy()  
        
        # Create new channel as combination of other channels
        channel = "GP"+"".join([c.upper() for c in self.channellist])
        # channel = "GPNZ"
        new_trace.stats.channel = channel
    
        result = 0 
        for tr in new_stream:
            if tr.stats.channel[2] in self.channellist:
                # Normalise each component by its RMS before adding, i.e., average power of signal
                result += tr.data / np.sqrt(np.mean(tr.data**2)) 
                    
        # Perform the calculation
        new_trace.data = result 
        
        if channel[2:] in self.channellist:
            stream.select(channel=channel)[0].data = result
        
        else: # Append new channel to stream
            stream.append(new_trace)
            
        # Updated stream with new channel
        return stream 
    
    
    def DetectPeaks(self, signal, numstrikes, fs=1000.0, hammer_duration=1000.0):
        """
        Detect first refracted P-wave arrivals from hammer strikes
        
        Parameters:
        -----------
        signal : NumPy array
            Seismic waveform data from source ObsPy stream
        numstrikes : NumPy array
            Number of hammer strikes to detect
        fs : float, default
            Sampling rate 
        hammer_duration : float, default
            Number of milliseconds hammer strike lasts
        
        Returns:
        -----------
        hammer_strikes : NumPy array
            Updated collection of processed seismic trace(s) with new channel
        """       
        
        # First identify candidate peaks based on amplitude
        signal_abs = np.abs(signal)
        
        # Specify height threshold to determine if hammer strike has been detected
        height_threshold = 0.8 * np.max(signal_abs)
        candidates, _ = find_peaks(signal_abs, height=height_threshold, distance=int(fs * 0.5))
        
        threshold = 20 # np.percentile(signal_abs,80)
        hammer_strikes = []
        for peak in candidates:
            # Check if peak is surrounded by quiet periods
            window_before = int(fs * 1.5)  # 1.5 seconds before
            window_after = int(fs * 1.5)   # 1.5 seconds after
        
            # Check to left of peak
            start = max(0, peak - window_before)
            end = peak - int(hammer_duration/2)
            segment_left = signal_abs[start:end]
            
            # Check to right of peak
            end = min(len(signal), peak + window_after)
            if peak + int(hammer_duration/2) > len(signal):
                start = peak
            else:
                start = peak + int(hammer_duration/2)
            segment_right = signal_abs[start:end]
            
            if (segment_right.mean() < threshold) and (segment_left.mean() < threshold):
                hammer_strikes.append(peak)
                
        hammer_strikes = np.array(hammer_strikes)
        
        # Remove peak from list of hammer strikes if it does not fall within cluster
        if len(hammer_strikes) > numstrikes:
            
            # Compute pairwise distances between hammer strikes
            distances = np.diff(hammer_strikes)
            distances = np.append(distances,distances[-1])
            
            ind = np.argsort(distances)[:numstrikes]
            hammer_strikes = hammer_strikes[ind]
                
        return hammer_strikes


    def SeismicDataProcess(self):
        """
        Process and stack seismic traces from hammer refraction survey
        
        Parameters:
        -----------
        signal : NumPy array
            Seismic waveform data from source ObsPy stream
        numstrikes : NumPy array
            Number of hammer strikes to detect
        fs : float, default
            Sampling rate 
        hammer_duration : float, default
            Number of milliseconds hammer strike lasts
        
        Returns:
        -----------
        self.streams_dict : dict
            Dictionary containing ObsPy stream of processed and stacked seismic 
            trace(s) from each refraction test
        """      
        
        # Initialise storage of streams at all source locations
        self.streams_dict = {}
        g = pyproj.Geod(ellps='WGS84') # define ellipsoid
        
        ######### Channels to be used: CHANGE AS NEEDED #########
        self.channellist = ['Z', 'N'] # channels to use
        channel = "GP" + ("".join(self.channellist))     
        
        self.srdistances = []
        
        ii = 0 # for indexing 
        
        indices = pd.MultiIndex.from_product([self.sources.index, self.snlist], 
                                             names=['Shot','Receiver'])
        self.srdf = pd.DataFrame(index=indices, 
                            columns=['SR-Distance','Index'])

        for it, i in enumerate(self.tests):
            shot = self.sources.UTC_shot_time[i]
            closest_node = self.sources.loc[i,'Serial Number']
                    
            if self.source_node is None: # if you are not using a roaming source node
                source = closest_node
            else:
                source = self.source_node
                    
            ys, xs = self.sources.loc[i,['Latitude','Longitude']]
                        
            rlist = []
            for receiver in self.snlist:
                # 6.a. Calculate geodesic distance using EPSG 4326 between source and receiver(s)
                yr,xr = self.receivers.loc[i, idx[str(receiver),:]]
                az_forward, az_backward, dist = g.inv(xs, ys, xr, yr) # forward azimuth, backward azimuth, geodesic distance 
                
                if receiver == closest_node: # at source location 
                    offset = 0
                else:
                    offset = int(dist)
                
                if offset >= 0:
                    # Only include receivers with positive offset 
                    rlist.append(receiver)
                    self.srdf.loc[tuple([i,receiver]),'SR-Distance'] = offset
                    self.srdistances = np.append(self.srdistances, offset)   
                    
                else:
                    self.srdf.loc[tuple([i,receiver]), :] = np.nan
                    
            # Number of hammer strikes for each test
            numstrikes = int(self.sources.loc[i,'Number of Strikes'])
        
            # Process source stream and detect first P-wave arrival
            stime, etime = self.sources.loc[i,['Shot start time','Shot end time']]
            offset = 0 # offset is 0 m at source location
            self.freqfilters, self.freqtypes = self.funfilter(offset)
            
            try:
                tilt_angle = self.tiltdf.loc[i,('Tilted Angle',str(source))]
            except:
                tilt_angle = 0 
                
            # Trim traces closely to first arrival of shot
            stream = self.RotateStream(self.allseisdict[source].slice(stime,etime), 
                                        tilt_angle)
            
            # Detect hammer strikes from largest signal amplitude, signifying hammer strike
            delta = stream.select(channel=channel)[0].stats.delta    
            signal = stream.select(channel=channel)[0].data
            hammer_strikes = self.DetectPeaks(signal, 
                                              numstrikes, 
                                              fs=1000, 
                                              hammer_duration=1000)
            times2 = np.array([stime + j * delta for j in hammer_strikes])
        
            fig, ax = plt.subplots(constrained_layout=True, figsize=(12,8))  
            plt.scatter(hammer_strikes, signal[hammer_strikes], color='blue', marker='*')
            plt.plot(signal,color='black')
            outfile = self.outpath + f"figures/source{i}-detected-hammer-strikes{numstrikes}-channel{channel}.png"
            plt.savefig(outfile, dpi=300, bbox_inches='tight')
            # plt.show()
        
            # Process and stack traces at each receiver
            times2 = np.sort(times2)
                   
            for _, receiver in enumerate(rlist):
                # Initialise
                self.streams_dict[ii] = Stream()
                self.srdf.loc[tuple([i,receiver]),'Index'] = ii
                stream = self.allseisdict[receiver].slice(stime,etime) # E,N,Z channels        
                offset = self.srdf.loc[idx[i,receiver],'SR-Distance']
                receiver_spacing = self.srdf.loc[idx[i,receiver],'Receiver-Spacing']
        
                self.freqfilters, self.freqtypes = self.funfilter(offset)
        
                # Correct for sensor tilt
                tilt_angle = self.tiltdf.loc[i,(str(receiver),'Tilted Angle')]
        
                for j,t in enumerate(times2):                            
                    # Trim traces closely to first arrival of shot
                    st = self.RotateStream(stream.slice(t - 0.1, t + 0.5),
                                       tilt_angle)
                        
                    # Only using channel of interest
                    tr = st.select(channel=channel)[0]
        
                    if j == 0:
                        starttime = t - 0.1
                        tr.stats.starttime = starttime
                        tr.stats.distance = offset
                        tr.stats.spacing = receiver_spacing
                        self.streams_dict[ii] = tr.copy()
                        self.streams_dict[ii].data = np.zeros_like(tr.data)
                        
                    self.streams_dict[ii].data += tr.data
                
                    # if j == 5:
                    #     tr.plot()
                
                ii += 1


    def StackTraces(self):
        """
        Create a dictionary to store stacked traces with same source-receiver 
        offset spacing in ObsPy stream
        
        Parameters:
        -----------
        
        Returns:
        -----------
        self.all_stacked_traces : dict
            Dictionary of ObsPy stream storing stacked traces
        """  
        
        starttime = self.streams_dict[0].stats.starttime # Start time does not matter since we are stacking traces with different timestamps, but it must be same for plotting purposes
        self.srdistances = np.unique(np.round(self.srdistances.astype(int),-1))
        srdf2 = self.srdf.copy().dropna().droplevel(level=0)
        srdf2['SR-Distance'] = srdf2['SR-Distance'].astype(int).round(-1)
        
        self.all_stacked_traces = Stream()  
        for station,offset in enumerate(self.srdistances):
            indices = np.where(srdf2['SR-Distance']==offset)[0]
            
            traces = Stream()  
            for j,ind in enumerate(indices):   
                # print(f'{offset}, {srdf2.iloc[ind, :]['SR-Distance']}')
                i = srdf2.iloc[ind, :]['Index']     
        
                # Initialise stream        
                if j == 0:
                    traces = self.streams_dict[i].copy()
                    traces.stats.station = str(station+1) 
                    traces.stats.starttime = starttime
                    traces.stats.distance = offset
                    
                else:
                    # trace = streams_dict[i].select(channel=channel).copy() # for multi-channel stream     
                    trace = self.streams_dict[i].copy()
                    print(trace.stats.distance)
                    traces.data += trace.data
                        
            # Combine channels after stacking traces with same source-receiver spacing
            self.all_stacked_traces.append(traces)  
    
    def FirstBreakPicker(self, sitename, allseisdict, tests, shotsdf, sources,
                    inpath, outpath, source_node=None):  
        
        """ 
        Run the seismic diving wave refraction worfklow
                       
        Parameters:
        -----------
        sitename : str
            Name of RAID site, e.g., 'mill-island', 'eais-plateau'
        allseisdict : dict
            Dictionary containing seismic waveform data from every station
        test : list or NumPy array
            Refraction test numbers to use 
        shotsdf : pandas DataFrame
            Metadata including recorded shot times 
        sources : pandas DataFrame
            Metadata including geolocations of seismic stations
        waypointdf : pandas DataFrame
            GPS geolocations of seismic stations and drill
        inpath : str
            Path to read data
        outpath : str
            Path to save outputs
        source_node : str, optional
            Serial number of source or roamer node if it exists
        
        Returns:
        -----------
        self.srdistances : list
            Source-receiver offset spacings 
        outputs : pandas DataFrame
            Herglotz-Wiechert outputs, including fitted traveltime and velocity
            depth profile
        points_df : pandas DataFrame
            If exists, clicked arrival times from spicey_plotter class
        """ 
        
        # Initialisation
        self.sitename = sitename
        self.allseisdict = allseisdict
        self.tests = tests
        self.shotsdf = shotsdf
        self.sources = sources
        self.source_node = source_node
        self.inpath = inpath
        self.outpath = outpath 
                
        self.geod = pyproj.Geod(ellps="WGS84")
        self.idx = pd.IndexSlice
        
        # Reset index for sources
        self.sources = self.sources.reset_index(drop=True)
        
        # Add source and receiver locations at each shot location
        self.receivers = pd.read_csv(self.inpath + f"{self.sitename}-receivers-metadata.csv", header=[0,1], index_col=0)
        
        # Serial number list of nodes
        self.snlist = [int(r) for r in self.receivers.columns.droplevel(-1).unique()]
        
        # Load tilted angles of nodes
        self.tiltdf = pd.read_csv(self.inpath + f"{self.sitename}-tiltled-angles.csv", header=[0, 1], index_col=0)

        self.filename = self.outpath + f'data/{self.sitename}-seis-traces-all-channels.pkl'

        """ 
        Create necessary directories to store outputs 
        """        
        self.create_dir()
        
        """ 
        Process and stack seismic traces from hammer refraction survey
        """  
        self.SeismicDataProcess()
        
        """ 
        Stack traces with same source-receiver offset spacing 
        """
        self.StackTraces()
        
        """
        Execute Herglotz-Wiechert inversion to calculate seismic velocity depth model
        """         
        
        # Pick first arrivals of P-waves
        offsets = []
        self.start_triggers = pd.DataFrame()
        starttime = self.all_stacked_traces[0].stats.starttime
        for station, stacked in enumerate(self.all_stacked_traces):
            # Run STA/LTA trigger plot
            st = stacked.copy()
            offset = int(st.stats.distance)
            offsets = np.append(offsets, offset)
            print(offset)
            # Detrend seismic waveform 
            tr = polynomial(st.data, order=3, plot=False)
            st.data = tr 
            
            if station == 0:
                t0 = st.stats.starttime
                tend = st.stats.endtime
                
            st.trim(t0, tend)
            times = np.array([st.stats.starttime + j * st.stats.delta for j in np.arange(0, st.stats.npts)])
            
            # Simple method works better than STA/LTA for p-wave arrival picker
            stdiff = np.abs(np.diff(st.data, 10))
            indx = np.argwhere(stdiff > 0.15 * np.max(np.abs(st.data)))
            start_trigger = indx[0][0]
            
            # Pick arrival time and then trim waveform at next station as arrival can only be later 
            arrival_time = times[start_trigger]
            t0 = arrival_time
        
            plt.figure()
            plt.title(f'Station {station} at Offset {offset} m')
            plt.plot(times, st.data, color='black')
            plt.plot(arrival_time, st.data[start_trigger], '*r')
            plt.show()
                
            # Order of columns should be distance_km, offset_m, travel_time_s, station
            travel_time = arrival_time - starttime
            point_list = [offset/1000, offset, travel_time, station]   
            self.start_triggers.loc[station+1, ['Distance (km)','Offset (m)','Travel time (s)','Station']] = point_list

        # Reshape into a proper DataFrame with columns
        ttdf = self.start_triggers.loc[:, ['Offset (m)','Travel time (s)']].copy()
        ttdf = pd.DataFrame({
            'x': ttdf['Offset (m)'].values,
            't': ttdf['Travel time (s)'].values
        })
        ttdf = ttdf.sort_values(by='x').reset_index(drop=True)
        df = ttdf.loc[1:,['x','t']].copy()
        df['t'] -= ttdf.loc[0,'t'] # subtracting arrival time to source
        df = df.dropna()
        df['t'] *= 1000 # convert to ms
        df = df.sort_values("x").reset_index(drop=True)
        fpath = self.outpath + f"figures/traces/{self.sitename}-hwi-refraction"
        
        outputs = inversion.DivingWaveAnalysis(df, Vice=3800/1000, plot_results=True, fpath=fpath)    
        outputs['ttmodel (ms)'] += ttdf.loc[0,'t']*1000
        
        outfile = self.outpath + f"figures/traces/processed/{self.sitename}-tracelineup-{self.channel}"
        plotter = spicey_plotter()
        points_df = plotter.SeismicWigglePlotter(
                    self.all_stacked_traces, 
                    outfile=outfile, 
                    stackedchannel=self.channel,  # Use actual channel name as string
                    channel=None,      
                    scale_factor=0.75, 
                    input_points=self.points_list, 
                    input_csv=None, 
                    traveltime_df=outputs
        ) 
   
        """ 
        Calculate shortest ray paths in the travel-time field using PyKonal
        """
        
        # Source/receiver geometry 
        rxs = offsets['Offset'].values.astype(float) # Receiver offsets
        sxs = np.array([0.]) # Source location
        
        # Minimum and maximum P-wave velocity (m/s) limits
        vmin = 300 
        vmax = 4000
        
        # Number of x,y grid points in Cartesian coordinate system
        nx = int(outputs['Offset (m)'].max())
        ny = int(outputs['z (m)'].max())
        
        outfile = outpath + f"{self.sitename}-velocity-depth"
        
        # Plot true velocity-depth on geometry
        vtrue = pd.DataFrame(columns=['z', 'v'],dtype=float)
        vtrue['v'] = outputs['v (m/ms)'].dropna() * 1000
        vtrue['z'] = outputs['z (m)'].dropna()
        
        # Instantiate PyKonal plotter class
        pyplotter = pykonal_plotter()
        _ = pyplotter.ShortestRayPath(
            vs=vtrue,
            rxs=rxs, 
            sxs=sxs,
            nx=nx,
            ny=ny,
            vmin=vmin, 
            vmax=vmax, 
            fpath=outfile
        )   
                    
        return self.srdistances, outputs, points_df                
