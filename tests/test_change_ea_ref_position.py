#   Copyright (c) European Space Agency, 2026.
#
#   This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#   is part of this source code package. No part of the package, including
#   this file, may be copied, modified, propagated, or distributed except according to
#   the terms contained in the file "LICENSE.txt".

"""Tests for changing the reference position of the epoch data and run supdate."""

__author__ = "Arancha Delgado"

import logging
import os
import pandas as pd
import numpy as np
from numpy.testing import assert_allclose

from gaiasupdate.epoch_astrometry import GaiaEpochAstrometryArchive
from gaiasupdate.change_reference_position import create_ref_triad, change_ea_ref_position

TEST_DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_data')

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_create_ref_triad():
    """Test to verify the fundamental properties of the reference triad."""
    ra = 123.45
    dec = -27.3
    p, q, r = create_ref_triad(ra, dec)

    assert np.allclose(np.dot(p, q), 0.0)
    assert np.allclose(np.dot(p, r), 0.0)
    assert np.allclose(np.dot(q, r), 0.0)
    assert np.allclose(np.linalg.norm(p), 1.0)
    assert np.allclose(np.linalg.norm(q), 1.0)
    assert np.allclose(np.linalg.norm(r), 1.0)
    assert np.allclose(np.cross(p, q), r)


def test_change_ref_pos_run_supdate_vosync():
    """Test source update of two VO sync sources after changing the ref position of the epoch data.
    Reproduce the results from a previous gaiasupdate execution.
    """
    sourceid_1 = 1
    sourceid_2 = 2

    # retrieval_type = 'EPOCH_ASTROMETRY_BRIGHT'
    logging.info(f"Read epoch data from the Gaia Archive. source_id: {sourceid_1}")
    file_1 = os.path.join(TEST_DATA_ROOT, 'change_ea_ref_pos', f'{sourceid_1}_vo_epoch_data.parquet')
    df_1 = pd.read_parquet(file_1)
    logging.info(f"Read epoch data from the Gaia Archive. source_id: {sourceid_2}")
    file_2 = os.path.join(TEST_DATA_ROOT, 'change_ea_ref_pos', f'{sourceid_2}_vo_epoch_data.parquet')
    df_2 = pd.read_parquet(file_2)

    logging.info(f"Changing reference position of {sourceid_2} to {sourceid_1}.")
    df_all = change_ea_ref_position(df_1, df_2)

    # Run source update
    model = '6p_constrained_colour'
    compute_excess_noise = True

    results = GaiaEpochAstrometryArchive.supdate(df_all, sourceid_1, model, compute_excess_noise)

    # From gaiasupdate test, not from an AGIS run
    file = os.path.join(TEST_DATA_ROOT, 'change_ea_ref_pos', f'{sourceid_1}_agis_source_update_results.parquet')
    agis_result_df = pd.read_parquet(file)

    linear_model_parameters = ['alpha', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    linear_model_error_parameters = ['alphaStar', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    agis_ppm_keys = [f'{s}' for s in linear_model_parameters]
    agis_ppm_error_keys = [f'{s}Error' for s in linear_model_error_parameters]

    expected_results = agis_result_df.loc[0, agis_ppm_keys].values.astype(float)
    expected_uncertainties = agis_result_df.loc[0, agis_ppm_error_keys].values.astype(float)
    actual_results = results['parameters']
    actual_uncertainties = results['parameters_formal_uncertainty']

    np.set_printoptions(precision=20, suppress=True)
    logging.info(f"expected_results = {expected_results[2:]}")
    logging.info(f"actual_results   = {actual_results[2:]}")
    assert_allclose(expected_results[2:], actual_results[2:], rtol=1e-9, atol=1e-20)

    logging.info(f"expected_uncertainties = {expected_uncertainties}")
    logging.info(f"actual_uncertainties   = {actual_uncertainties}")
    assert_allclose(expected_uncertainties, actual_uncertainties, rtol=1e-9, atol=1e-20)
    assert agis_result_df.loc[0, 'nObsAl'] == results['n_measurements']


def test_change_ref_pos_run_supdate_vosync_plus_nominal():
    """Test source update of VO sync + nominal sources after changing the ref position of the epoch data.
    Comparison between gaiasupdate and AGIS run data.
    """
    sourceid_vosync = 3
    sourceid_nominal = 4

    # retrieval_type_vosync = 'EPOCH_ASTROMETRY_BRIGHT'
    logging.info(f"Read epoch data from the Gaia Archive. VO sync source_id: {sourceid_vosync}")
    file_vosync = os.path.join(TEST_DATA_ROOT, 'change_ea_ref_pos', f'{sourceid_vosync}_vo_epoch_data.parquet')
    df_vosync = pd.read_parquet(file_vosync)
    # retrieval_type_nominal = 'EPOCH_ASTROMETRY'
    logging.info(f"Read epoch data from the Gaia Archive. Nominal source_id: {sourceid_nominal}")
    file_nominal = os.path.join(TEST_DATA_ROOT, 'change_ea_ref_pos', f'{sourceid_nominal}_epoch_data.parquet')
    df_nominal = pd.read_parquet(file_nominal)

    logging.info(f"Changing reference position of {sourceid_nominal} to {sourceid_vosync}.")
    df_all = change_ea_ref_position(df_vosync, df_nominal)

    # Run source update
    model = '6p_constrained_colour'
    compute_excess_noise = True

    results = GaiaEpochAstrometryArchive.supdate(df_all, sourceid_vosync, model, compute_excess_noise)

    # Data from an AGIS run
    file = os.path.join(TEST_DATA_ROOT, 'change_ea_ref_pos', f'{sourceid_vosync}_agis_source_update_results.parquet')
    agis_result_df = pd.read_parquet(file)

    linear_model_parameters = ['alpha', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    linear_model_error_parameters = ['alphaStar', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    agis_ppm_keys = [f'{s}' for s in linear_model_parameters]
    agis_ppm_error_keys = [f'{s}Error' for s in linear_model_error_parameters]

    expected_results = agis_result_df.loc[0, agis_ppm_keys].values.astype(float)
    expected_uncertainties = agis_result_df.loc[0, agis_ppm_error_keys].values.astype(float)
    actual_results = results['parameters']
    actual_uncertainties = results['parameters_formal_uncertainty']

    np.set_printoptions(precision=15, suppress=True)
    logging.info(f"expected_results = {expected_results[2:]}")
    logging.info(f"actual_results   = {actual_results[2:]}")
    assert_allclose(expected_results[2:], actual_results[2:], rtol=5e-3, atol=1e-6)

    logging.info(f"expected_uncertainties = {expected_uncertainties}")
    logging.info(f"actual_uncertainties   = {actual_uncertainties}")
    assert_allclose(expected_uncertainties, actual_uncertainties, rtol=5e-3, atol=1e-6)
    assert agis_result_df.loc[0, 'nObsAl'][0] == results['n_measurements']
