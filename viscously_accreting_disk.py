import matplotlib.pyplot as plt
import numpy as np

"""
Numerically solves d_t\Sigma = 3/r * d_r(r^1/2 d_r(\nu \Sigma r^1/2))
Uses the implicit method for the diffusion part and the Lax-Friedrich method for the advection part
Shows the solution for \Sigma(r, t) as an animation 

"""

def gaussian(x, mu, sigma):
    #Returns a Gaussian with mean mu and width sigma 

    return(1 / np.sqrt(2 * np.pi * sigma**2) * np.exp(- (x - mu)**2 / (2 * sigma**2)))


def evolve_disk(x, f, beta, Ngrid, Nsteps, xlim, ylim):
    #Solves the differential equation that describes the behaviour of viscously accreting disks (eq 1 in HW3) and plot it as an animation

    #Set up plot
    plt.ion()
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set_xlim([xlim[0], xlim[1]])
    ax.set_ylim([ylim[0], ylim[1]])
    ax.set_xlabel(r'$r$', fontsize=30)
    ax.set_ylabel(r'$\Sigma(r, t)$', fontsize=30)
    ax.tick_params(axis='both', which='major', labelsize=25) 
    ax.tick_params(length=15, width=3, which='major')
    ax.tick_params(length=10, width=2, which='minor')

    #Plot the initial state
    ax.plot(x, f, color='gray', lw=3, ls='-') #Sigma(r, 0); keep in background of plot for reference during whole animation

    #Plot the updating Sigma(r, t) that will change with t
    data, = ax.plot(x, f, '.', ms=10, color='red')
    fig.canvas.draw #draw object on the plot

    for n in range(Nsteps): #loop through timesteps and plot as animation

        #Set boundary conditions on velocity
        u[0] = -abs(u[1])
        u[-1] = -abs(u[-2])

        ###############
        #Diffusion term (following section 2.4 of Writing Hydro Codes Advection and Diffusion class material) 

        A = np.eye(Ngrid-2) * (1 + 2 * beta) + np.eye (Ngrid-2, k=1) * -beta + np.eye (Ngrid-2, k=-1)* -beta #set up matrix

        #Apply appropriate boundary conditions on A: outflow
        A[0, 0] = 1; A[0, 1] = 0
        A[-1, -1] = 1; A[-1, -2] = 0
        #Calculate diffusion term
        f_diffusion = np.linalg.solve(A, f[1:Ngrid-1])

        ###############
        #Advection term: Lax-Friedrichs method

        alpha = u*dt/2/dr #calculate factor for second term
        f_advection = 0.5*(f[2:] - f[:Ngrid-2]) - alpha[1:Ngrid-1] * (f[2:] - f[:Ngrid-2])

        ################
        #Add the two terms (equivalent to splitting the operator)

        f[1:Ngrid-1] = f_diffusion + f_advection

        #Apply boundary conditions on f: outflow
        f[0] = f[1]
        f[-1] = f[-2]

        ################
        
        #Update plot to animate the result
        data.set_ydata(f)
        data.set_label("t=%s"%n) #label the timestep
        fig.legend(fontsize=30, bbox_to_anchor=[0.9, 0.87]) 
        plt.pause(0.01) #set frame rate for animation
        
    plt.show(block=True) #keep the last frame of animation up

if __name__ == "__main__":

    #Set up grid
    Ngrid = 500 #number of data points in grid
    Nsteps = 200 #number of steps in grid
    rlims = [0, 2] #minimum r value
    ylims = [0, 11] #y limits for plotting
    dr = 0.01 #r step
    dt = 0.01 #time step

    #Set up physical parameters
    nu = 0.1 #kinematic viscosity
    D = 3*nu #diffusive coefficient
    beta = D * dt/ dr**2 #constant

    #Set up grid of radius and velocity values
    r = np.linspace(rlims[0], rlims[1], Ngrid) 
    u = np.ones(Ngrid) * -0.1

    #Make sure timestep is such that the Lax-Friedrichs method will be stable
    if dt < dr/abs(u[0]):
        pass
    else:
        raise ValueError("The time step must be <= dr/u to have a stable solution! Please choose a smaller dt")
    
    #Set Sigma(r, 0) as a narrow Gaussian at the center of the grid
    mu = (rlims[1] - rlims[0])/2 #set at center of grid
    sigma = 0.04 #set a small width to approximate starting with a delta function; thin ring
    Sigma = gaussian(r, mu, sigma)

    #Evolve the disk and plot it as an animation
    evolve_disk(r, Sigma, beta, Ngrid, Nsteps, rlims, ylims)