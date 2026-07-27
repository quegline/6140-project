# Final Project Claude Usage

### load_and_shape_data.py
Asked Claude to "create a function to test if two datasets are in agreement on grid projection and size given EPS:4326 as the standard". The result is the function check_grid().

Was having major issues with projection, asked Claude to make a standard corner proejction change in get_densified_albers_bounds

### prediction_modeling.ipynb
Asked Claude to explore the combined Zarr dataset and confirm whether it was in a usable format for a Naive Bayes model. It identified that the data was gridded rather than tabular and that the severe class imbalance and encoded missing values needed handling before modeling.

Asked Claude how to measure feature importance for a Naive Bayes model, which has no built-in importance scores. It recommended permutation importance, used to rank which environmental features most predict wildfire.

Asked Claude whether excluding the erc and bi fire-danger indices made sense given they're derived from the other weather variables; confirmed the collinearity/circularity concern and dropped them.


