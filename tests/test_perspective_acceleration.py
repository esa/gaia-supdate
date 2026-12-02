#   Copyright (c) European Space Agency, 2026.
#
#   This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#   is part of this source code package. No part of the package, including
#   this file, may be copied, modified, propagated, or distributed except according to
#   the terms contained in the file "LICENSE.txt".

"""Tests for the source update with perspective acceleration.

Based on the results discussed in:
GAIA-C3-TN-LU-LL-061 available at `Public DPAC documents <https://www.cosmos.esa.int/web/gaia/public-dpac-documents>`__.
The data used in these tests are from preliminary cycle04 data.

Authors
-------
    Johannes Sahlmann

"""
import logging
import os

from astropy.table import Table
import astropy.units as u
import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from tests.constants import TEST_DATA_ROOT
from gaiasupdate.constants import TCB_REFERENCE_EPOCH, DR4_REFERENCE_EPOCH
from gaiasupdate.epoch_astrometry import GaiaSourceEpochAstrometryCu9

logger = logging.getLogger()
logger.setLevel(logging.INFO)

mas_to_rad = u.milliarcsecond.to(u.rad)


@pytest.mark.parametrize('dataset', ['ll061', 'agis47'])
def test_solve_for_perspective_acceleration(dataset):
    """Test the source update with perspective acceleration.

    Two tests are implemented. One reproduces the dataset and results discussed in
    [GAIA-C3-TN-LU-LL-061](https://dms.cosmos.esa.int/COSMOS/doc_fetch.php?id=504573), Appendix E.
    The second uses the agis4.7 dataset, but no assertions are made.

    """
    # Barnard's star Gaia DR4 source_id
    selected_source_id = 4472832822427129472

    # read epoch astrometry data
    if dataset == 'll061':
        dat = Table.read(os.path.join(TEST_DATA_ROOT, 'perspective_acceleration', 'lpcBS.fits'))
        df = dat.to_pandas()

        # generate a dataframe that looks like CU9 format
        df0 = pd.DataFrame()
        df0['scanPosAngle'] = np.rad2deg(df['theta'])
        df0['parallaxFactorAl'] = df['fw']
        df0['DeltaT'] = df['DeltaT']
        df0['obsTimeBaryCorr'] = df0['DeltaT'] * 1e9
        df0['centroidPosAl'] = df['w']
        df0['relative_time_year'] = (df['tB_rev'] - 5370.125526) / 1460.999980
        df0['obsTimeTcb'] = ((df0['relative_time_year'] - df0['DeltaT'] * (
            u.second.to(u.year)) + DR4_REFERENCE_EPOCH.jyear - TCB_REFERENCE_EPOCH.jyear) * (
            u.year.to(u.nanosecond))).astype(np.int64)
        df0['sourceId'] = selected_source_id
        df0['centroidPosErrorAl'] = 0.1
        df0['dec0'] = 0.1
        df0['ra0'] = 0.2
        df0['transitId'] = 10
        df0['component_index'] = 5
        df0['multipeak'] = False

        source_df = df0.drop(index=[133, 316], errors="ignore").copy()
        exploded = True
    else:
        # the agis47 dataset is affected by a few outliers. These are not filtered here.
        file_epoch_astrometry_parquet = os.path.join(TEST_DATA_ROOT, 'perspective_acceleration', f'{selected_source_id}_{dataset}_epoch_astrometry.parquet')
        source_df = pd.read_parquet(file_epoch_astrometry_parquet)
        exploded = False

    sea = GaiaSourceEpochAstrometryCu9.from_dataframe(source_df, selected_source_id, is_exploded=exploded)

    sea.epoch_data = sea.epoch_data.gaiacentroid.filter_null_from_column(sea.epoch_data.epochastrometrycu9._scan_angle_column)
    sea.epoch_data = sea.epoch_data.gaiacentroid.filter_null_from_column('obsTimeBaryCorr')

    sea.epoch_data = sea.epoch_data.gaiacentroid.filter_out_skymapper()
    sea.epoch_data = sea.epoch_data.gaiacentroid.filter_on_multipeak()

    sea.epoch_data.epochastrometrycu9.set_relative_time()
    sea.epoch_data = sea.epoch_data.epochastrometrycu9.set_scan_angle_derived_columns()

    # # select only measurements used by AGIS
    if dataset != 'll061':
        sea.epoch_data = sea.epoch_data.epochastrometrycu9.filter_on_used_by_agis()

    # compute the source update and check results
    source_update_results = sea.compute_perspective_acceleration()
    assert source_update_results['success'] == 1

    actual_parameters = source_update_results['results']['parameters']
    if dataset == 'll061':
        # see Eq. (49) in LL-061
        expected_parameters = np.array([-0.146310, -0.697899, +546.910638, -801.669022, +10364.274847, -12990.755622])
        assert_allclose(actual_parameters, expected_parameters, atol=1e-6)
    else:
        logging.info(actual_parameters)

    logging.info(f"mur = {source_update_results['results']['parameters'][-1]} +/- {source_update_results['results']['parameters_normalised_uncertainty'][-1]} mas/yr")
    logging.info(source_update_results['results']['solution_statistic'])
