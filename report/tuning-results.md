# Tuning Results

We tried every combination of four Random Forest settings (number of trees 100/300/500, max depth 5/10/none, minimum leaf size 1/5/20, and features per split sqrt/half/all), 81 in total, training each on 1980-2010 and scoring it on 2011-2018 by how many of each season's top 15 picks made All-NBA. The best score was 91 of 120 hits (75.8%), reached by three combinations, and it matched the untuned forest we started with, so tuning did not improve the model.
 
Scores ranged from 84 to 91 hits. The one clear pattern is that limiting depth to 5 hurts (86.1 average hits, against 88.4 with no depth limit), while the number of trees and the leaf size barely matter. 

We keep the original settings (300 trees, no depth limit, leaf size 1, sqrt features) for the final test, since they tie for the best score and are the cheapest of the tied options. 