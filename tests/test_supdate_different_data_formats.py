#   Copyright (c) European Space Agency, 2026.
#
#   This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#   is part of this source code package. No part of the package, including
#   this file, may be copied, modified, propagated, or distributed except according to
#   the terms contained in the file "LICENSE.txt".

"""Tests of supdate method using different data formats.

Authors
-------
    Arancha Delgado

"""
import logging
import os
import pandas as pd
import numpy as np
from astroquery.gaia import GaiaClass
import pytest

from tests.constants import TEST_DATA_ROOT
from gaiasupdate.epoch_astrometry import GaiaEpochAstrometryCu9, \
    GaiaEpochAstrometryArchive, GaiaSourceEpochAstrometryArchive

logger = logging.getLogger()
logger.setLevel(logging.INFO)

skip_on_github = pytest.mark.skipif(os.getenv("GITHUB_ACTIONS") == "true",
                                    reason="Skipped on GitHub Actions")


def test_data_cu9():
    """Test supdate using parquet file in CU9 data format."""
    sourceid = 2

    epoch_astro_file = os.path.join(TEST_DATA_ROOT, 'constrained_colour', f'{sourceid}_epoch_astrometry.parquet')
    df = pd.read_parquet(epoch_astro_file)

    res_cu9 = GaiaEpochAstrometryCu9.supdate(df, sourceid)

    assert len(df) == 160
    assert len(res_cu9) == 21


@skip_on_github
def test_from_gacs_datalink():
    """Test supdate retrieving data using from_gacs_data_link method."""
    sourceid = 6910140485597027584
    # VOTABLE
    epoch_astro = GaiaSourceEpochAstrometryArchive.from_gacs_datalink(sourceid)

    res = GaiaEpochAstrometryArchive.supdate(epoch_astro.epoch_data, sourceid)
    assert len(epoch_astro.epoch_data) == 810
    assert len(res) == 21

    # CSV
    epoch_astro_csv = GaiaSourceEpochAstrometryArchive.from_gacs_datalink(sourceid,
                                                                          format='csv',
                                                                          )

    res_csv = GaiaEpochAstrometryArchive.supdate(epoch_astro_csv.epoch_data, sourceid)
    assert len(epoch_astro_csv.epoch_data) == 810
    assert len(res_csv) == 21


@skip_on_github
def test_astroquery():
    """Test supdate retrieving data using Gaia Astroquery."""
    sourceid = 6910140485597027584

    gaia_data_server = 'https://gea.esac.esa.int/'
    data_release = 'Gaia DR4'
    data_structure = 'DATAMODEL_GAIA'

    gaia = GaiaClass(gaia_tap_server=gaia_data_server, gaia_data_server=gaia_data_server)
    gaia.login()

    # VOTABLE
    ea_data = gaia.load_data(ids=[sourceid], data_release=data_release, data_structure=data_structure,
                             retrieval_type='EPOCH_ASTROMETRY', format='votable')

    epoch_astro_df = pd.concat([v[0].to_table().to_pandas() for v in ea_data.values()])
    res_vot = GaiaEpochAstrometryArchive.supdate(epoch_astro_df, sourceid)
    assert len(epoch_astro_df) == 81
    assert len(res_vot) == 21

    # CSV
    ea_data_csv = gaia.load_data(ids=[sourceid], data_release=data_release, data_structure=data_structure,
                                 retrieval_type='EPOCH_ASTROMETRY', format='csv')

    epoch_astro_csv_df = pd.concat([v[0].to_pandas() for v in ea_data_csv.values()])
    res_csv = GaiaEpochAstrometryArchive.supdate(epoch_astro_csv_df, sourceid)
    assert len(epoch_astro_csv_df) == 81
    assert len(res_csv) == 21
