# Source data and attribution

The ScaleCast license applies to the original software and regional model. The data products and third-party libraries retain their own terms. Keep this notice with the sample.

## CERRA and ERA5

The example contains modified Copernicus Climate Change Service information for 2022. The European Commission and ECMWF accept no responsibility for uses of the Copernicus information or data in this example. The [C3S citation guidance](https://confluence.ecmwf.int/spaces/CKB/pages/197704114/How+to+acknowledge+and+cite+a+Climate+Data+Store+CDS+catalogue+entry+and+the+data+published+as+part+of+it) and the catalogue entries below provide the credits and applicable terms.

| Record at the Copernicus Climate Data Store | How the example uses it |
| --- | --- |
| [CERRA single levels](https://doi.org/10.24381/cds.622a565a) | Initial and verifying mean sea level pressure, 2 m temperature and 2 m relative humidity |
| [CERRA pressure levels](https://doi.org/10.24381/cds.a39ff99f) | Initial and verifying temperature, geopotential and relative humidity at 500 and 850 hPa |
| [ERA5 single levels](https://doi.org/10.24381/cds.adbb2d47) and [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6) | Initial atmospheric conditions for the precomputed global model at 00 UTC on 6 November 2022 |

The catalogue lists CC BY for these products. The regional fields cover a 512 × 512 subset of the CERRA grid and are stored as float32 NetCDF. The initial analysis supplies the regional state. The subsequent analyses provide the reference for evaluation.

## Forecast guidance

The global forecasts use 24 consecutive steps of the [Pangu-Weather 3 h model](https://github.com/198808xc/Pangu-Weather) initialized from ERA5. The example provides 24 fields on a 128 × 208 grid. Pangu-Weather model weights are distributed separately under the [authors’ terms](https://github.com/198808xc/Pangu-Weather#license).

K. Bi et al. (2023). [Accurate medium-range global weather forecasting with 3D neural networks](https://doi.org/10.1038/s41586-023-06185-3). Nature 619, 533–538.

## Static fields and maps

The terrain field uses interpolated [NOAA NCEI ETOPO 2022](https://doi.org/10.25921/fd45-gt74) relief grid. It includes bathymetry. The checkpoint stores its min–max transform, computed in float32 over the fixed CERRA crop without clipping negative elevations. The coordinate file stores latitude and longitude.

The plotting code uses preprojected, public-domain coastlines and national boundaries from [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) at 1:110 million. Their resolution is coarser than the weather grid. Map outlines illustrate geography only.

## Software

The project uses [PyTorch](https://pytorch.org/), [safetensors](https://github.com/huggingface/safetensors), [NumPy](https://numpy.org/), [netCDF4-python](https://github.com/Unidata/netcdf4-python), [Matplotlib](https://matplotlib.org/) and [Pillow](https://python-pillow.org/). Install them separately. Their authors retain their own copyrights and license terms.
