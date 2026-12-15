#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 12:43:41 2026

@author: shyla
"""

import math
import numpy as np
import pandas as pd
idx = pd.IndexSlice
import functools
import matplotlib.pyplot as plt
import scipy
from scipy import interpolate, integrate, optimize 

class inversion:
    """
    This class performs diving wave analysis to calculate the depth-velocity 
    and depth-density profiles from first refracted arrivals based on Herglotz-
    Wiechert inversion. It has applications to shallow over-snow seismic 
    refraction surveys.
    
    Based on Julian Scott's MATLAB implementation (British Antarctic Survey, 2008)
    and modified by Shyla Kupis (University of Tasmania, 2024)
    """
    
    def __init__(self):
        """
        Initialize inversion class 
        """        
        
        self.fig = None
        self.ax = None
        self.outputs = pd.DataFrame()     
    
    def integrand(self, x, vel):
        """
        Setup arccosh integrand for depth calcuation using the exponential 
        slowness model parameters and apparent velocity
                
        Parameters:
        -----------
        x : float or numpy.ndarray
            Epicentral distance or integration variable [m]
        vel : float
            Apparent velocity at the surface [m/ms] 
            (velocity propagating along surface)
            
        Requirements:
        -------------
        self.a : numpy.ndarray
            Array of 5 exponential model parameters [A1, A2, A3, A4, A5],
            where seismic slowness = A1*A2*exp(-A2*x) + A3*A4*exp(-A4*x) + A5
            
        Returns:
        --------
        float or numpy.ndarray
            Computed integrand value for depth [dimensionless]
        """        
        
        a = self.a
        s = a[0]*a[1]*np.exp(-a[1]*x) + a[2]*a[3]*np.exp(-a[3]*x) + a[4]
        t = s*vel # apparent velocity/velocity progating along surface
        
        # arccosh requires t >= 1
        if np.any(t < 1):
            t = np.maximum(t, 1.0 + 1e-10)  # Clamp to valid range
    
    
        y = np.arccosh(t)
    
        return y
    
    def zvel(self):  
        """
        Solve the integrand function for depth using exponential slowness model 
        parameters and apparent velocity
 
        Parameters:
        -----------
        None
        
        Requirements:
        -------------
        self.a : numpy.ndarray
            Fitted exponential model parameters 
            
            
        Returns:
        --------
        
        """
        
        z = []            
        Distance = np.append(np.arange(0.1,10),np.arange(10,301,1))
        Distance = np.append(np.arange(1,30),np.arange(30,1001,10))
    
        # 1/(dt(x)/dx), t(x) travel time corresponding to slowness in source-receiver offset domain
        # first derivative of uniformly sampled slowness traveltime curve
        a = self.a
        velocity = 1/(a[0]*a[1]*np.exp(-a[1]*Distance) + a[2]*a[3]*np.exp(-a[3]*Distance) + a[4])
        for vel,x in zip(velocity,Distance):
            # integrating for depth at epicentral distance for ray where apparent velocity is vp
            # outputs integral of function and absolute error
            # out = integrate.quad(functools.partial(self.integrand, vel=vel, a=a), 0, x, args=())
            integrand_with_vel = functools.partial(self.integrand, vel=vel)
            out = integrate.quad(integrand_with_vel, 0, x)
            out = (1/math.pi)*out[0]
            z = np.append(z,out)
                
        self.v = velocity #.real
        self.z = z #z.real    

    def zdensity(self):
        """
        Calculate depth-density profile from the empirical relationship that
        density has with seismic velocity (Kohnen, 1972). 
               
        
        Parameters:
        -----------
        None
        
        Returns:
        --------
        
        """
        
        # Density of ice
        roi = 917 # in kgm^-3
        # roi = 908 # in kgm^-3
    
        # Empirically-derived density calculation from Kohnen (1972)
        # Seismic velocity values from zvel() method
        Vcomplex = np.asarray((self.Vice - self.v)/2.25, dtype=complex)
        ro = roi * np.power(1 + np.power(Vcomplex, 1.22), -1)
        self.ro = ro.real
        # ro = (0.239*v) - 0.002 # Byrd station, Kohnen 1973) 
        
        if hasattr(self, 'vs'):
            Vs_complex = np.asarray((self.Vs_ice - self.vs)/0.95, dtype=complex)
            ro_s = roi * np.power(1 + np.power(Vs_complex, 1.17), -1)
            self.ro_s = ro_s.real
            

    def firn_air_content(self, ro_p, zp, ro_s=None, zs=None):
        """
        Compute porosity and firn air content from the density-depth profile 
        for P-wave and/or S-wave velocities
        
        Parameters:
        -----------
        None
        
        Returns:
        --------
        
        """
        
        # Density of ice
        roi = 917 # in kg/m3

        # P-wave porosity at each depth
        self.zp = zp 
        self.ro_p = ro_p
        self.phi = (roi - self.ro_p) / roi
        zp_max = self.z[-1]        
        
        # Interpolate phi as a callable for integrate.quad
        phi_func = interpolate.interp1d(self.z, self.phi, bounds_error=False, fill_value=0.0)
        self.FAC, fac_err = integrate.quad(phi_func, 0, zp_max)
        print(f"FAC to {zp_max:.1f} m depth: {self.FAC:.3f} m (+/-{fac_err:.2e})")
    
        # S-wave porosity (if S-wave density profile exists)
        if (ro_s is not None) and (zs is not None):
            self.zs = zs
            self.ro_s = ro_s
            
            self.phi_s = (roi - self.ro_s) / roi
            zs_max = self.zs[-1]
    
            phi_s_func = interpolate.interp1d(self.zs, self.phi_s, bounds_error=False, fill_value=0.0)
            self.FAC_s, fac_err_s = integrate.quad(phi_s_func, 0, zs_max)
            print(f"FAC (S-wave) to {zs_max:.1f} m depth: {self.FAC_s:.3f} m (+/-{fac_err_s:.2e})")
            
        return 


    def firn_age(self, rho_surface, accumulation, T_mean, rho_crit=0.55, rho_pco=0.83):
        """
        Estimate firn age-depth profile using the Herron-Langway (1980)
        steady-state firn densification model
    
        Parameters
        ----------
        rho_surface : float
            Surface snow density (Mg/m3)
        accumulation : float
            Mean annual accumulation rate A (m w.e. yr-1).
        T_mean : float
            Mean annual site temperature (K)
        z_max : float, optional
            Density at pore close-off depth (Mg/m3)
        
        Returns
        -------
        self.age : np.array
            Firn age at each depth in years
        self.z_age : np.array
            Corresponding depth values (m)

        """
        
        R = 8.314 # J/K mol
        roi = 0.917 # Mg/m3
    
        z = self.z
        rho = self.ro / 1000 # kg/m3 to Mg/m3

        # Density must be in (0, roi) for the log transform to be defined
        valid = ((z >= 0) & (rho > 0) & (rho < rho_pco))
        z_valid = z[valid]
        ro_valid = rho[valid]
        k = np.zeros_like(ro_valid)
        C = np.zeros_like(ro_valid)
        
        if len(z_valid) < 2:
            raise ValueError("Insufficient valid depth-density pairs for regression.")
    
        # Log-linear transform 
        y = np.log(ro_valid / (roi - ro_valid))
    
        # Linear regression to solve for C in Herron and Langway (1980) model        
        # Least squares through origin: C = (zTy) / (zTz)
        C = np.zeros_like(ro_valid)
        
        # Compute derivative dy/dz numerically
        dydzvalid = np.gradient(y, z_valid)
        
        # Zone 1
        mask1 = ro_valid <= rho_crit
        C0 = np.mean(dydzvalid[mask1])  # mean slope in zone 1
        ix = np.sum(mask1)
        
        # Zone 2
        mask2 = (ro_valid > rho_crit) & (ro_valid < rho_pco)
        C1 = np.mean(dydzvalid[mask2])  # mean slope in zone 2
        
        C = np.zeros_like(ro_valid)
        C[:ix] = C0
        C[ix:] = C1
        self.C = C
    
        # Fitted density profile from C 
        # rho_fit = rho_ice * exp(C*z) / (1 + exp(C*z))
        self.ro_fit = np.full_like(rho, np.nan, dtype=float)
        ro_fit = roi * np.exp(C * z_valid) / (1 + np.exp(C * z_valid))
        self.ro_fit[:len(ro_valid)] = ro_fit
        
        # Regression diagnostics
        y_pred = C * z_valid
        r2 = 1 - (np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)) 
    
        print(f"Densification rates C0: {C0:.3f} 1/m and C1: {C1:.3f} 1/m")
        print(f"R-squared : {r2:.3f}")
        
        # Zone-dependent rate constant
        # Zones 1 and 2    
        k[:ix] = 11  * np.exp(-10160 / (R * T_mean))
        k[ix:] = 575 * np.exp(-21400 / (R * T_mean))
                        
        a = ((np.log(self.C) - np.log(k * roi)) / np.log(accumulation)) + 1
    
        # Firn age
        denom = k * accumulation**a
        rho0_term = np.log(roi - rho_surface)
        rho_term = np.log(np.maximum(roi - ro_valid, 1e-6)) # avoid log(0)
    
        # Firn age at each depth in years
        self.age = np.full_like(rho, np.nan, dtype=float)
        self.z_age = np.full_like(rho, np.nan, dtype=float)
        self.ro_bco = np.full_like(rho, np.nan, dtype=float)

        age = (rho0_term - rho_term) / denom
        self.age[:len(ro_valid)] = age
        self.z_age[:len(ro_valid)] = z_valid
        self.ro_bco[:len(ro_valid)] = ro_valid
        
        print(f"Age at {int(z_valid[-1])} m depth : {int(age[-1])} yr")
    
        return self.age, self.z_age


    def elastic_moduli(self, vp, ro_p, vs, ro_s):
        """
        Compute elastic moduli from P- and S-wave velocity-depth profiles
        
        Parameters
        ----------
    
        Returns
        ------
        self.mu    : shear modulus  [Pa]
        self.K     : bulk modulus   [Pa]
        self.sigma : Poisson's ratio [dimensionless]
        vp         : P-wave velocity on self.z grid [m/s]
        ro_p       : P-wave density on self.z grid [kg/m3]        
        vs         : S-wave velocity on self.z grid [m/s]
        ro_s       : S-wave density on self.z grid [kg/m3]                
        """
        
        # Convert velocities to m/s
        vp_ms = vp * 1e3 # m/s
        vs_ms = vs * 1e3 # m/s
    
        self.mu = ro_s * vs_ms**2 # Pa
        self.K = ro_p * vp_ms**2 - (4/3) * ro_s * vs**2 # Pa
        self.sigma = (vp**2 - 2*vs**2) / (2*(vp**2 - vs**2))
    
        print(f"Shear modulus range : {self.mu.min()/1e6:.2f} – {self.mu.max()/1e6:.2f} MPa")
        print(f"Bulk modulus range : {self.K.min()/1e6:.2f} – {self.K.max()/1e6:.2f} MPa")
        print(f"Poisson's ratio range : {self.sigma.min():.2f} – {self.sigma.max():.2f}")
    
        return self.mu, self.K, self.sigma

        
    def twoway(self):
        """
        Compute the two-way travel time as a function of depth using the 
        calculated velocity profile and extrapolate to 150 m depth. 
        
        Parameters:
        -----------
        None
        
        Returns:
        --------
        tuple : (numpy.ndarray, numpy.ndarray)
            Two-way travel times and corresponding depths
        """        
        
        # Use seismic velocity and depth values from zvel() method
        zunique, ind = np.unique(self.z, return_index=True)
        vunique = self.v[ind]
        
        # Filter out NaN/inf values
        valid = np.isfinite(zunique) & np.isfinite(vunique) & (zunique > 0)
        zunique = zunique[valid]
        vunique = vunique[valid]
        
        if len(zunique) < 2:
            raise ValueError("Insufficient valid depth-velocity pairs")
        
        zmax = np.floor(zunique[-1])
        if not np.isfinite(zmax) or zmax < 1:
            raise ValueError(f"Invalid zmax: {zmax}")
            
        zmax = np.floor(zunique[-1])
        print(zmax)
        zi = np.arange(0.5,(zmax-0.5) + 1)
        f = interpolate.interp1d(zunique, vunique, fill_value='extrapolate')
        vi = f(zi)
        
        # Now calculate the travel time for each metre travelled from the surface using the
        # velocity at the centre of each depth range
        
        twtti = 2/vi # For each step
    
        # Check size and if less than 150 m extrapolate this down to 150 m using self.Vice
        n = twtti.shape[0]
        if n < 150:
            twtti = np.append(twtti,2/self.Vice*np.ones(150-n,))
            zmax = 150
            
        # Now calculate total cumulative travel time
        self.twtt = np.cumsum(twtti) # Total culmulative
        self.ztwtt = np.arange(1,zmax+1) # Corresponding depth values
        
        return self.twtt, self.ztwtt
     
    def analyfun(self, params):
        """ 
        Find the optimal travel-time curve fitting parameters to Kirchner and 
        Bentley's (1979) exponential formulation by minimising the objective function. 
        
        Travel Time Model:
        -----------------
        t(x) = A*(1-exp(-B*x)) + C*(1-exp(-D*x)) + E*x
        
        Based on Kirchner and Bentley (1979) exponential formulation for
        seismic slowness inversion in the source-to-receiver offset domain.
        
        Parameters:
        -----------
        params : list or numpy.ndarray
            Exponential model parameters to optimize
            
        Returns:
        --------
        float
            Sum of squared errors between observed and fitted travel times
        """        
        
        A = params[0]
        B = params[1]
        C = params[2]
        D = params[3]   
        # Kirchner and Bentley (1979) exponential equation
        FittedCurve = A*(1-np.exp(-B * self.x)) + C*(1-np.exp(-D * self.x))
        if len(params) > 4:
            E = params[4]
            FittedCurve += E * self.x
            
        # Sum of squared errors using observed travel-time data
        ErrorVector = FittedCurve - self.tdata
        self.error = np.sum(ErrorVector**2)
        
        return self.error
        
    def DivingWaveAnalysis(self, df, Vice=3800/1000, Vs_ice=1900/1000, 
                           rho_surface=None, accumulation=None, T_mean=None,
                           plot_results=False, fpath=None):
        """
        Diving-wave analysis workflow for seismic velocity and density profiles
        from shallow seismic surveys with polar and permafrost applications
        
        This main method handles travel-time data pre-processing and curve fitting
        for calculations of seismic velocity, density, and two-way travel-time
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input travel time data with columns:
            - 'x' : Source-receiver offsets [m]
            - 't' : First arrival travel times [ms]
        Vice : float, default=3.8
            Reference P-wave velocity for glacial ice [m/ms]
            Typical range: 3.7-3.9 m/ms for Antarctic ice
        Vs_ice : float, default=1.9
            Reference S-wave velocity for glacial ice [m/ms]
        rho_surface : float, optional
            Surface snow density (kg/m3). Required for firn_age calculation
        accumulation : float, optional
            Mean annual accumulation rate (m w.e. yr-1). Required for firn_age calculation
        T_mean : float, optional
            Mean annual site temperature (K). Required for firn_age calculation                        
        plot_results : bool, default=False
            Whether to generate and display analysis plots
        fpath : str, optional
            File path prefix for saving output files (.csv, .png, .txt)
            
        Outputs Generated:
        -----------------
        CSV Files:
        - {fpath}.csv : Observed data and HWI-derived results from diving-wave analysis 
        
        Text Files:
        - {fpath}-outputs.txt : Formatted parameter summary of fitted 
        traveltime curve parameters
        
        Plot Files (if plot_results=True):
        - {fpath}-density-depth.png : Density profile with markers at pore 
        close-off and glacial ice depth
        - {fpath}-results.png : Four-panel summary plot of fitted travel-time
        data, depth-velocity, depth-density, and two-way travel-time curve
            
        Returns:
        --------
        pandas.DataFrame
            Complete analysis results with columns:
            - 'Offset (m)' : Source-receiver offsets
            - 'tt (ms)' : Observed travel times  
            - 'xmodel (m)' : Modelled offsets
            - 'ttmodel (ms)' : Fitted travel times
            - 'z (m)' : Depth values
            - 'v (m/ms)' : Velocity profile
            - 'ro (kg/m3)' : Density profile
            - 'ztwtt (m)' : Two-way travel time depths
            - 'twtt (ms)' : Two-way travel times
        """
          
        df['x'] = np.abs(df['x'])  # Force positive offsets
        df = df[df['x'] > 0]       # Remove zero offsets
        df = df[df['t'] > 0]       # Remove zero/negative travel times
        df = df.groupby('x')['t'].mean().reset_index()
        self.df = df.sort_values('x').reset_index(drop=True)

        if len(self.df) < 5:
            raise ValueError(f"Insufficient data points: {len(self.df)}")
    
        self.fpath = fpath
        self.Vice = Vice
        self.Vs_ice = Vs_ice
        self.plot_results = plot_results
        
        self.x = self.df['x'].values.astype(float)
        self.t = self.df['t'].values.astype(float)
        print(f"{self.x} and {self.t}")
        a = np.zeros(5)
        p = np.array([10, 0.09, 30, 0.007],dtype=float) # Use temp parameter p
        self.tdata = self.t - self.x / self.Vice # subtracting parameter a5 because we are not changing it
        a[:4] = scipy.optimize.fmin(self.analyfun,x0=p) # uses the Nelder-Mead simplex algorithm to find the minimum
        
        # # Estimate initial parameters from data
        # x_max = self.x.max()
        # t_max = self.tdata.max()
        
        # p0 = np.array([
        #     t_max * 0.3,    # A1: ~30% of max reduced travel time
        #     3.0 / x_max,    # A2: decay length ~ 1/3 of max offset
        #     t_max * 0.5,    # A3: ~50% of max reduced travel time  
        #     0.3 / x_max,    # A4: slower decay
        # ], dtype=float)
        
        # # Add bounds to keep parameters physical
        # bounds = [
        #     (0.1, t_max * 2),      # A1 > 0
        #     (1e-4, 1.0),           # A2 > 0, reasonable decay rate
        #     (0.1, t_max * 2),      # A3 > 0
        #     (1e-5, 0.1),           # A4 > 0, slower decay
        # ]
        
        # result = optimize.minimize(self.analyfun, x0=p0, method='L-BFGS-B', bounds=bounds)
        # if not result.success:
        #     print(f"Warning: Optimizer did not converge: {result.message}")
            
        # a[:4] = result.x   
        a[4] = 1 / self.Vice
        self.a = a   
        
        # Diagnostic: check if the fit is physical
        print(f"Fitted parameters: {self.a}")
        test_x = np.linspace(0.1, self.x.max(), 50)
        test_slowness = a[0]*a[1]*np.exp(-a[1]*test_x) + a[2]*a[3]*np.exp(-a[3]*test_x) + a[4]
        print(f"Slowness range: {test_slowness.min():.6f} to {test_slowness.max():.6f}")
        print(f"Velocity range: {1/test_slowness.max():.2f} to {1/test_slowness.min():.2f} m/ms")
        
        if np.any(test_slowness <= 0):
            raise ValueError("Fitted model has non-positive slowness - unphysical result")
        
        # else: # for case when Vice is allowed to be optimized
        #     p = np.array([10, 0.09, 30, 0.007, 1/self.Vice],dtype=float) # Use temp parameter p for test 4
        #     self.tdata = self.t
        #     self.a = scipy.optimize.fmin(self.analyfun, x0=p) # uses the Nelder-Mead simplex algorithm to find the minimum
        
        self.analyfun(p) # curve fitting error
        print(self.a)
        
        # Give model fited values at 1 m intervals
        xi = np.arange(0, self.x[-1] + 1)
        ti = self.a[0] * (1 - np.exp(-self.a[1] * xi)) + self.a[2] * (1-np.exp(-self.a[3] * xi)) + self.a[4] * xi
        
        # Now run function zvel to give a velocity depth profile
        self.zvel()    
        
        # Now run an empirically-derived function to provide density profile
        self.zdensity()
            
        # Compute porosity and firn air content
        # self.firn_air_content()
        
        # Compute firn age if site parameters are provided
        if all(site_params is not None for site_params in [rho_surface, accumulation, T_mean]):
            self.firn_age(rho_surface, accumulation, T_mean)
            
        else:
            print("Skipping firn age: rho_surface, accumulation, and T_mean not provided.")                

        # Compute elastic moduli if S-wave velocity profile is provided
        if hasattr(self, 'vs') and hasattr(self, 'ro_s'):
            self.elastic_moduli()
            
        else:
            print("Skipping elastic_moduli: S-wave velocity and density profiles not provided.")

            
        # Now run a function to calculate two-way travel time
        self.twtt, self.ztwtt = self.twoway() 
            
        if self.plot_results:   
            
            # Only plot if PCO depth is reached
            densitydiff = self.ro - 830
            if np.max(densitydiff) >= 0: 
            
                self.fig, self.ax = plt.subplots(constrained_layout=True, figsize=(12,8))   
                self.ax.plot(self.ro, self.z, linewidth=4, color='black')

                # Add Stage I label with offset
                stage1_depth = self.z[np.argmin(np.abs(densitydiff))]    
                self.ax.plot(830,stage1_depth,color='red',markersize=25,marker='*')
                self.ax.annotate('Pore-close off depth (830 kg/m3)', 
                            xy=(830, stage1_depth),
                            xytext=(25, -10),  # offset points
                            textcoords='offset points',
                            fontsize=18,
                            va='center')
                
                # Add Stage II label if glacial ice density is reached
                densitydiff = self.ro-917
                if np.max(densitydiff) >= 0:
                    
                    stage2_depth = self.z[np.argmin(np.abs(densitydiff))]
                    self.ax.plot(917,stage2_depth,color='red',markersize=25,marker='*')
                    self.ax.annotate('Glacial ice (917 kg/m3)', 
                                xy=(917, stage2_depth),
                                xytext=(20, 0),  # offset points
                                textcoords='offset points',
                                fontsize=18,
                                va='center')
            
                self.ax.set_xlabel('Density (kg/m3)', fontsize=30)
                self.ax.set_ylabel('Depth (m)', fontsize=30)
                self.ax.tick_params(axis='both', which='major', length=10, width=2, labelsize=25)
                self.ax.tick_params(axis='both', which='minor', length=5, width=1, labelsize=25)
                outfile = self.fpath + "-pco-depth-density.png"
                self.fig.savefig(outfile, dpi=300, bbox_inches='tight')
                print(f"Figure saved as {outfile}")
                plt.show()
                
                # Reset
                self.fig = None
                self.ax = None
                
            else:
                print(f"Pore close-off depth is not reached. Max firn density is {np.max(self.ro)} kg/m3.")
                
            # Plotting travel time data    
            # Create the 2x2 subplot figure
            self.fig, ((self.ax1, self.ax2), (self.ax3, self.ax4)) = plt.subplots(2, 2, figsize=(12, 10))
            
            self.ax1.plot(self.x, self.t,'xk')
            self.ax1.plot(xi,ti,'-k')
            self.ax1.set_xlabel('Distance (m)')
            self.ax1.set_ylabel('Travel time (ms)')
            
            self.ax2.plot(1000.* self.v, self.z)
            self.ax2.grid()
            self.ax2.set_xlabel('Velocity (m/s)')
            self.ax2.set_ylabel('Depth (m)')
            self.ax2.invert_yaxis()
            
            self.ax3.plot(self.ro, self.z) 
            self.ax3.grid()
            self.ax3.set_xlabel('Density (kg/m3)')
            self.ax3.set_ylabel('Depth (m)')
            self.ax3.invert_yaxis()
            
            self.ax4.plot(self.twtt, self.ztwtt)
            self.ax4.grid()
            self.ax4.set_xlabel('Two-way travel time (ms)')
            self.ax4.set_ylabel('Depth (m)')
            self.ax4.invert_yaxis()
            
            outfile = self.fpath + "-results.png"
            self.fig.savefig(outfile, dpi=300, bbox_inches='tight')
            plt.show()
            
        # Output as a csv file
        m1, m2, m3, m4 = len(self.x), len(xi), len(self.z), len(self.ztwtt)
        outputs = pd.DataFrame(index=np.arange(0,np.max([m1,m2,m3,m4])),
                                     columns=['Offset (m)','tt (ms)','xmodel (m)','ttmodel (ms)','z (m)','ro (kg/m3)','ztwtt (m)','twtt (ms)'])
        outputs.loc[0:m1-1,'Offset (m)'] = self.x
        outputs.loc[0:m1-1,'tt (ms)'] = self.t
        outputs.loc[0:m2-1,'xmodel (m)'] = xi
        outputs.loc[0:m2-1,'ttmodel (ms)'] = ti
        outputs.loc[0:m3-1,'z (m)'] = self.z
        outputs.loc[0:m3-1,'v (m/ms)'] = self.v
        outputs.loc[0:m3-1,'ro (kg/m3)'] = self.ro
        outputs.loc[0:m4-1,'ztwtt (m)'] = self.ztwtt
        outputs.loc[0:m4-1,'twtt (ms)'] = self.twtt
        
        # Save outputs to csv file
        self.outputs = outputs
        self.outputs.to_csv(self.fpath + '.csv')
        
        # writing outputs to comma-delimited text file
        outfile = self.fpath +'-fitted-traveltime-curve-parameters.txt'
        with open(outfile,'w') as file:
            # Write data to text file
            file.write('A1, A2, A3 ,A4, A5,\n')
            formatted_row = ', '.join([f'{value:8.5f}' for value in self.a])
            file.write(f'{formatted_row}\n')  
            file.write('self.Vice = 1/A5 (m/s),\n')   
            value = self.Vice * 1000
            file.write(f'{value:8.0f}\n')
            file.write('Fitting error,\n')
            file.write(f'{self.error:8.4f}\n')

        return self.outputs