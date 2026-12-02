#   Copyright (c) European Space Agency, 2026.
#
#   This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#   is part of this source code package. No part of the package, including
#   this file, may be copied, modified, propagated, or distributed except according to
#   the terms contained in the file "LICENSE.txt".

"""Tests for the constrained-colour source update on SIFCF data.

Authors
-------
    Johannes Sahlmann
    Arancha Delgado

"""
import logging
import os
import pandas as pd
import numpy as np
from numpy.testing import assert_allclose

from tests.constants import TEST_DATA_ROOT
from gaiasupdate.epoch_astrometry import GaiaSourceEpochAstrometryCu9, GaiaEpochAstrometryCu9, GaiaEpochAstrometryArchive
from gaiasupdate.solver import DesignEquation

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_constrained_colour_source_update_sifcf():
    """Test the source update with Heaviside weighting.

    The reference data were obtained with AGIS and setting gaia.cu3.agis.useHeavisideWeights=true.
    Test data from AGIS 4.8: SIFCF epoch astrometry data and solution for comparison

    """
    sourceid = 1
    # read epoch astrometry data - SIFCF
    file = os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_epoch_astrometry.parquet')
    epoch_astrometry_df = pd.read_parquet(file)

    agis_result_df = pd.read_parquet(os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_agis_source_update_results.parquet'))

    linear_model_parameters = ['alpha', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    linear_model_error_parameters = ['alphaStar', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    agis_ppm_keys = [f'{s}' for s in linear_model_parameters]
    agis_ppm_error_keys = [f'{s}Error' for s in linear_model_error_parameters]

    epoch_astrometry_all = GaiaEpochAstrometryCu9.from_dataframe(epoch_astrometry_df)

    # the native unit of H01Correction is TDI*nm, but in LPCcentroid and EpochAstrometry it has been converted to mas*mum
    # for this test dataset, the unit of nuEff, pseudoColour etc. is in 1/nm

    # therefore we convert the factors here from mas*mum -> mas*nm
    # the -1 factor originates in the -1 factor used in
    # gaia.cu3.agis.algo.gis.sourceimpl.SourceUpdateCalculatorWrapper.calcUpdate:
    # dEtaZeta[length] = -xCalibration[stripIdx];
    epoch_astrometry_all.epoch_data['colourFactorAl'] *= -1e3
    epoch_astrometry_grouped = epoch_astrometry_all.epoch_data.groupby('sourceId')

    for selected_source_id, source_df in epoch_astrometry_grouped:
        sea = GaiaSourceEpochAstrometryCu9.from_dataframe(source_df, selected_source_id)

        results = sea.compute_source_parameters_like_dr4()

        logging.info(results['solution_statistic'])
        logging.info(f"AGIS chi2Al   = {agis_result_df.loc[0, 'chi2Al']}")

        expected_results = agis_result_df.loc[0, agis_ppm_keys].values.astype(float)
        expected_uncertainties = agis_result_df.loc[0, agis_ppm_error_keys].values.astype(float)
        actual_results = results['parameters']
        actual_uncertainties = results['parameters_formal_uncertainty']

        np.set_printoptions(precision=15, suppress=True)
        logging.info(f"expected_results = {expected_results[2:]}")
        logging.info(f"actual_results   = {actual_results[2:]}")
        assert_allclose(expected_results[2:], actual_results[2:], rtol=3e-4)

        logging.info(f"expected_uncertainties = {expected_uncertainties}")
        logging.info(f"actual_uncertainties   = {actual_uncertainties}")
        assert_allclose(expected_uncertainties, actual_uncertainties, rtol=1e-4)
        assert agis_result_df.loc[0, 'nObsAl'] == results['n_measurements']


def test_sifcf_supdate_archive():
    """Test to source update as in DR4. Model is 6p_constrained_colour and excess noise is not recomputed.
    """
    sourceid = 1
    # read epoch astrometry data - SIFCF
    file = os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_epoch_astrometry_archive.parquet')
    epoch_astrometry_df = pd.read_parquet(file)

    agis_result_df = pd.read_parquet(os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_agis_source_update_results.parquet'))

    linear_model_parameters = ['alpha', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    linear_model_error_parameters = ['alphaStar', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    agis_ppm_keys = [f'{s}' for s in linear_model_parameters]
    agis_ppm_error_keys = [f'{s}Error' for s in linear_model_error_parameters]

    # run source update
    results = GaiaEpochAstrometryArchive.supdate(epoch_astrometry_df, sourceid)

    logging.info(results['solution_statistic'])
    logging.info(f"AGIS chi2   = {agis_result_df.loc[0, 'chi2Al']}")

    expected_results = agis_result_df.loc[0, agis_ppm_keys].values.astype(float)
    expected_uncertainties = agis_result_df.loc[0, agis_ppm_error_keys].values.astype(float)

    actual_results = results['parameters']
    actual_uncertainties = results['parameters_formal_uncertainty']

    np.set_printoptions(precision=15, suppress=True)
    logging.info(f"expected_results = {expected_results[2:]}")
    logging.info(f"actual_results   = {actual_results[2:]}")
    assert_allclose(expected_results[2:], actual_results[2:], rtol=3e-4)

    logging.info(f"expected_uncertainties = {expected_uncertainties}")
    logging.info(f"actual_uncertainties   = {actual_uncertainties}")
    assert_allclose(expected_uncertainties, actual_uncertainties, rtol=1e-4)
    assert agis_result_df.loc[0, 'nObsAl'] == results['n_measurements']


def test_sifcf_supdate_cu9():
    """Test to source update as in DR4. Model is 6p_constrained_colour and excess noise is not recomputed.
    """
    sourceid = 1
    # read epoch astrometry data - SIFCF
    file = os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_epoch_astrometry.parquet')
    epoch_astrometry_df = pd.read_parquet(file)

    agis_result_df = pd.read_parquet(os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_agis_source_update_results.parquet'))

    linear_model_parameters = ['alpha', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    linear_model_error_parameters = ['alphaStar', 'delta', 'varpi', 'muAlphaStar', 'muDelta', 'pseudoColor']
    agis_ppm_keys = [f'{s}' for s in linear_model_parameters]
    agis_ppm_error_keys = [f'{s}Error' for s in linear_model_error_parameters]

    # run source update
    results = GaiaEpochAstrometryCu9.supdate(epoch_astrometry_df, sourceid)

    logging.info(results['solution_statistic'])
    logging.info(f"AGIS chi2   = {agis_result_df.loc[0, 'chi2Al']}")

    expected_results = agis_result_df.loc[0, agis_ppm_keys].values.astype(float)
    expected_uncertainties = agis_result_df.loc[0, agis_ppm_error_keys].values.astype(float)

    actual_results = results['parameters']
    actual_uncertainties = results['parameters_formal_uncertainty']

    np.set_printoptions(precision=15, suppress=True)
    logging.info(f"expected_results = {expected_results[2:]}")
    logging.info(f"actual_results   = {actual_results[2:]}")
    assert_allclose(expected_results[2:], actual_results[2:], rtol=3e-4)

    logging.info(f"expected_uncertainties = {expected_uncertainties}")
    logging.info(f"actual_uncertainties   = {actual_uncertainties}")
    assert_allclose(expected_uncertainties, actual_uncertainties, rtol=1e-4)
    assert agis_result_df.loc[0, 'nObsAl'] == results['n_measurements']


def test_sifcf_supdate_archive_vs_cu9():

    sourceid = 1
    # read epoch astrometry data with archive format
    file1 = os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_epoch_astrometry_archive.parquet')
    epoch_astrometry_df_archive = pd.read_parquet(file1)

    file2 = os.path.join(TEST_DATA_ROOT, 'sifcf', f'{sourceid}_epoch_astrometry.parquet')
    epoch_astrometry_df_cu9 = pd.read_parquet(file2)

    # run source update
    results_archive = GaiaEpochAstrometryArchive.supdate(epoch_astrometry_df_archive, sourceid)
    results_cu9 = GaiaEpochAstrometryCu9.supdate(epoch_astrometry_df_cu9, sourceid)

    archive_res = results_archive['parameters']
    archive_uncert = results_archive['parameters_formal_uncertainty']
    cu9_res = results_cu9['parameters']
    cu9_uncert = results_cu9['parameters_formal_uncertainty']

    assert_allclose(archive_res, cu9_res, rtol=0, atol=0)
    assert_allclose(archive_uncert, cu9_uncert, rtol=0, atol=0)
