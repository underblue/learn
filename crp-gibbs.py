#!/usr/bin/env python

#   Copyright (C) 2026 Simon Crase

#   This program is free software: you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation, either version 3 of the License, or
#   (at your option) any later version.

#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.

#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

'''Attempt to cluster data using simple Gibbs sampling'''

from argparse import ArgumentParser
from pathlib import Path
from time import time
from matplotlib.pyplot import figure, show
from matplotlib import rc
import numpy as np
from scipy.stats import norm
from scipy.spatial.distance import euclidean
from shared.utils import Logger,get_moving_average,user_has_requested_stop
from crp import Cluster, Process, plot_generated, StepTracker, plot_cluster_sizes

class Dataset:
    '''
    This class encapsulates the input data
    
    Attributes:
        z           The data points
        centroids   Centroids for all clusters
        mu          Mean used to generate centroids
        sigma0      Standard deviation used to generate centroids
        sigma1      Standard deviation used to generate data points
        alpha       Used to determine whether to create a new cluster
        n           Number of data points
        d           Dimensionality
    '''
    def __init__(self,data,input):
        input_file = (Path(data) / input).with_suffix('.npz')
        data = np.load(input_file,allow_pickle=True)
        self.z = data['z']
        self.centroids = data['centroids']
        self.mu = data['mu']
        self.sigma0 = data['sigma0']
        self.sigma1 = data['sigma1']
        self.alpha = data['alpha']
        self.n,self.d = self.z.shape
        Logger.get_instance().log(f'Loaded {self.n:,} Points, dimension={self.d} from {input_file}')        
        
class InferredCluster(Cluster):
    '''
    This class represents a cluster that has been inferred from data
    
    Attributes:
        sum_points   Used to calculate centroid
        indices      The points in cluster, represented by their indices in the data
        colour       Colour for displaying points in cluster
    '''
    def __init__(self, d=2, rng=np.random.default_rng()):
        super().__init__(rng=rng)
        self.sum_points = np.zeros((d))
        
    def get_centroid(self):
        '''
        Establish centroid for points
        '''
        return self.sum_points / len(self)

    def add_point(self, z_index, point):
        '''
        Add point to cluster and adjust centroid
        '''
        super().append(z_index)
        self._adjust_centroid(point)

    def remove_point(self, z_index, point):
        '''
        Remove point from cluster and adjust centroid
        '''
        self.indices.remove(z_index)
        self._adjust_centroid(-point)

    def _adjust_centroid(self, point):
        self.sum_points += point


class Clusterer(Process):
    '''
    This class clusters data 
    
    Attributes:
        alpha       Controls probability of creating a new cluster 
        z           The points to be clustered
        n           Number of points
        d           Number of dimensions for points
        clusters    List of clusters that have been found (some may have become emptied during processing)
        sigma       Assumed value fo standard deviation          
        zindices    Cluster assigned to each point
        empty       A list of clusters that have become emptied during processing
    '''
    def __init__(self, z, n, d, rng=np.random.default_rng(), alpha=4.0,sigma = 0.5):
        super().__init__(alpha=alpha, rng=rng)
        self.z = z
        self.n = n
        self.d = d
        self.clusters = []
        self.sigma = sigma
        self.zindices = Cluster.UNASSIGNED * np.ones((n), dtype=int)
        self.empty = []
        
    def get_clusters(self):
        '''
        Get list of clusters
        '''
        return self.clusters

    def start(self):
        '''
        At the start of the run, place first poinbt in a new cluster
        '''
        z_index = self.rng.choice(self.n)
        z_chosen = self.z[z_index]
        cluster = InferredCluster(d=self.d, rng=self.rng)
        self.clusters.append(cluster)
        cluster.add_point(z_index, z_chosen)
        self.zindices[z_index] = 0  # The point is in the first cluster

    def step(self):
        '''
        Choose one point at random and place it in a cluster
        
        Returns:
            An indication of whether an assignment was changed
        '''
        z_index = self.rng.choice(self.n)
        z_chosen = self.z[z_index]
        priors = self.create_probabilities(self.clusters)
        likelihoods = self.get_likelihoods(z_chosen, len(priors))
        cluster_index = self.rng.choice(len(self.clusters) + 1,
                                        p=self.get_posteriors(priors, likelihoods))
 
        index_of_existing_cluster = self.zindices[z_index]

        # If point is already in the correct cluster we have nothing to do
        if index_of_existing_cluster == cluster_index:  return False
        
        Logger.get_instance().log(f'About to place point zindex={z_index},in cluster={cluster_index}',level=Logger.DEBUG)

        # Now deal with the case where the point is in some other cluster
        
        if index_of_existing_cluster > Cluster.UNASSIGNED:
            Logger.get_instance().log(f'Need to remove point {z_index} from existing cluster ={index_of_existing_cluster}',level=Logger.DEBUG)
            existing_cluster = self.clusters[index_of_existing_cluster]
            existing_cluster.remove_point(z_index,z_chosen)
            if len(existing_cluster) == 0:
                Logger.get_instance().log(f'Cluster {index_of_existing_cluster} is empty',level=Logger.DEBUG)
                self.empty.append(index_of_existing_cluster)
                
        # If a fresh cluster is needed, first try to recycle an empty one
        
        if cluster_index == len(self.clusters):  
            try:
                cluster_index = self.empty.pop()
            except IndexError:
                self.clusters.append(InferredCluster(d=self.d, rng=self.rng))
        
        # Add point to cluster
        
        self.clusters[cluster_index].add_point(z_index,z_chosen)
        self.zindices[z_index] = cluster_index
        Logger.get_instance().log(f'Count={sum(len(cluster) for cluster in self.clusters)}',level=Logger.DEBUG)
        return True

    def get_posteriors(self, priors, likelihoods):
        '''
        Calculate posteriors using Bayes' Theorem: the normalized product of likelihood and priors.
        '''
        product = priors * likelihoods
        return product / sum(product)

    def get_likelihoods(self, z_chosen, m):
        '''
        Calculate likelihood that chosen point is in each existing cluster or in a new one.
        
        Parameters:
            z_chosen
            m          Length of array that is to be returned. It is equal to the
                       number of exisitng clusters plus 1, to allow for the possibility
                       that a new cluster will be needed.
        '''
        likelihoods = np.ones(m)
        for i, cluster in enumerate(self.clusters):
            if len(cluster) > 0:    # Existing non-empty cluster
                distance = euclidean(z_chosen, cluster.get_centroid())
                likelihoods[i] = norm.pdf(distance, scale=self.sigma)
            else:                   # Empty cluster
                likelihoods[i] = 0
        return likelihoods

class ClusteringStepTracker(StepTracker):
    '''
    This class is used to record and plot progress towards convergence
    
    Attributes:
        changes        Frequency with which cluster assignments are changing
        report_points  Steps numbers when samples were taken
        change_count   Number of times an assigment has changed during latest step
        freq           Sampling frequency
        window_size    User to plot running average of rate of change
    '''
    
    def __init__(self,N,tables,freq):
        super().__init__(N,tables)
        self.changes = []
        self.report_points = []
        self.change_count = 1
        self.freq = freq
        self.window_size = 5
        
    def increment_count(self):
        '''
        Used each time a cluster assignment changes to record this fact
        '''        
        self.change_count += 1
        
    def record_changes(self,step_number):
        '''
        Used periodically to record changes to cluster assignment
        '''
        self.report_points.append(step_number)
        self.changes.append(self.change_count/self.freq)
        self.change_count = 0   
    
    def plot(self,ax=None):
        '''
        Plot cluster formation and progress towards convergence
        '''
        xs,ys = get_moving_average(self.report_points,self.changes,window_size=self.window_size)
        ax1 = ax.twinx()
        ax1.plot(self.report_points,self.changes,label='Raw rate of change',c='xkcd:blue')
        ax1.plot(xs,ys,label=f'Average, window={self.window_size}',c='xkcd:red')
        ax1.set_ylabel('Rate of Change')
        ax1.set_ylim(0,1)
        ax1.legend(title='Allocations to clusters',loc='lower center')
        super().plot(ax)
        
def parse_args():
    parser = ArgumentParser(description=__doc__)
    plotfile = Path(__file__).stem
    alpha = 5.0
    figs = './figs'
    data = './data'
    N = 1000
    freq = 100
    logfiles = './logfiles'
    sigma = 0.5
    
    parser.add_argument('input', help='Data file')
    parser.add_argument('--logfiles', default=logfiles, help='Location of log files [{logfiles}]')
    parser.add_argument('--show', default=False, action='store_true', help='Controls whether plot will be displayed')
    parser.add_argument('--figs', default=figs, help=f'Location for storing plot files [{figs}]')
    parser.add_argument('--seed', default=None, type=int, help='Used to initialize random number generator')
    parser.add_argument('--data', default=data, help=f'Location of data files [{data}]')
    parser.add_argument('--N', type=int, default=N, help=f'Number of iterations [{N}]')
    parser.add_argument('--freq', type=int, default=freq, help=f'Used to report progress [{freq}]')
    parser.add_argument('--alpha', default=alpha, type=float, help=f'Controls probability of creating a new cluster [{alpha}]')
    parser.add_argument('--plotfile', default=plotfile, help=f'Name of plotfile [{plotfile}]')
    parser.add_argument('--sigma', default=sigma, type=float, help=f'Standard deviation [{sigma}]')
    return parser.parse_args()

def plot_centroids(clusterer,originals=None,ax=None,xlim=None,ylim=None):
    '''
    Plot centroids so we can compare with those read from crp.py
    
    Parameters:
        originals   List of centroids that were used to generate data
        ax          Axis for plotting
        xlim        Used to scale to match plotting data
        ylim        Used to scale to match plotting data
    '''
    # Find non-empty clusters -- Issue #141
    clusters_non_empty = [cluster for cluster in clusterer.get_clusters() if len(cluster) > 0]
    cluster_lengths = [len(cluster) for cluster in clusters_non_empty]
    
    centroids = np.array([cluster.get_centroid() for cluster in clusters_non_empty])
    sizes = np.array([len(cluster) for cluster in clusters_non_empty])
    ax.scatter(centroids[:,0],centroids[:,1],marker='+',label=f'Centroids ffrom clustering',s=sizes)   
    ax.scatter(originals[:,0],originals[:,1],marker='x',label='Centroids from data generation')
    ax.legend()
    ax.set_title('Comparison of centroids from original clusters with generated')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    
def main():
    rc('font', **{'family': 'serif',
                  'serif': ['Palatino'],
                  'size': 8})
    rc('text', usetex=True)

    start = time()
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    with Logger(Path(__file__).stem, path=args.logfiles, level=Logger.INFO) as logger:     
        dataset = Dataset(args.data,args.input)
        z = dataset.z
        clusterer = Clusterer(z, dataset.n, dataset.d, rng=rng, alpha=args.alpha,sigma=args.sigma)
        tracker = ClusteringStepTracker(args.N,clusterer.clusters,args.freq)
        clusterer.start()
        tracker.step(0)
        for i in range(1, args.N):
            if clusterer.step(): tracker.increment_count()
            tracker.step(i)
            if i % args.freq == 0:
                Logger.get_instance().log(f'Step {i:,} of {args.N:,}: changes = {tracker.change_count}')
                tracker.record_changes(i)
            if user_has_requested_stop():
                break

        fig = figure(figsize=(12, 12))
        fig.suptitle(
            r'$\alpha=$' + f'{args.alpha}, ' +
            r'$\sigma=$' + f'{args.sigma} '
        )
        
        plot_cluster_sizes(clusterer.get_clusters(), ax=fig.add_subplot(2, 2, 1),show_legend=False)
        
        tracker.plot(ax=fig.add_subplot(2, 2, 2))
        
        ax3 = fig.add_subplot(2, 2, 3)
        plot_generated(z, clusterer.get_clusters(), 
                       dimensionality=dataset.d, ax=ax3,
                       title='Clustered Data')
 
        plot_centroids(clusterer,
                       originals=dataset.centroids,
                       ax=fig.add_subplot(2, 2, 4), 
                       xlim=ax3.get_xlim(),
                       ylim=ax3.get_ylim())
         
        fig.tight_layout(pad=3, h_pad=4)
        fig.savefig((Path(args.figs) / args.plotfile).with_suffix('.png'))        

        elapsed = time() - start
        minutes = int(elapsed / 60)
        seconds = elapsed - 60 * minutes
        Logger.get_instance().log(f'Elapsed Time {minutes} m {seconds:.2f} s')

    if args.show:
        show()

if __name__ == '__main__':
    main()
