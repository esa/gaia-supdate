#   Copyright (c) European Space Agency, 2026.
#
#   This file is subject to the terms and conditions defined in file "LICENSE.txt", which
#   is part of this source code package. No part of the package, including
#   this file, may be copied, modified, propagated, or distributed except according to
#   the terms contained in the file "LICENSE.txt".

"""Module to change the reference position of the epoch data.

Algorithm from Gaia Data Release 4. The astrometric solution.
Appendix D.2. Changing the reference point.
"""

__author__ = "Arancha Delgado"

import pandas as pd
import numpy as np
from astroquery.gaia import GaiaClass
from numpy import nan as NaN

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.simplefilter(action="ignore", category=FutureWarning)

false = False
true = True
mas2deg = (1 / 3600) * 1e-3
deg2mas = 3.6e+6


def create_ref_triad(ra, dec):
    """
    Define the reference triad for the chosen reference point RA and Dec.

    Parameters
    ----------
    ra: float
        Right Ascension.
    dec: float
        Declination.

    Returns
    -------
    The triad p, q, r.

    """
    ra_rad = np.deg2rad(ra)
    dec_rad = np.deg2rad(dec)
    sin_ra = np.sin(ra_rad)
    cos_ra = np.cos(ra_rad)
    sin_dec = np.sin(dec_rad)
    cos_dec = np.cos(dec_rad)

    p = np.array([-sin_ra, cos_ra, 0.0])
    q = np.array([-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec])
    r = np.array([cos_dec * cos_ra, cos_dec * sin_ra, sin_dec])

    return p, q, r


def compute_new_ref_position(df, p0, q0, r0, p1, q1, r1):
    """
    Compute epoch astrometry in the position of other source set as reference.

    Parameters
    ----------
    df: pandas dataframe
    p0, q0, r0: narray
        Reference triad.
    p1, q1, r1: narray
        Other position triad.

    Returns
    -------
    Pandas dataframe
        Dataframe moved to the new reference position.

    """
    p0, q0, r0, p1, q1, r1 = map(np.asarray, (p0, q0, r0, p1, q1, r1),)

    def compute_row(row):
        al = np.asarray(row["centroid_pos_al"], dtype=float)
        ac = np.asarray(row["calculated_pos_ac"], dtype=float)
        angle = np.deg2rad(np.asarray(row["scan_pos_angle"], dtype=float))

        sin_angle = np.sin(angle)
        cos_angle = np.cos(angle)
        al_rad = np.deg2rad(al * mas2deg)
        ac_rad = np.deg2rad(ac * mas2deg)

        a0 = al_rad * sin_angle - ac_rad * cos_angle
        d0 = al_rad * cos_angle + ac_rad * sin_angle
        u = r0 + a0[:, None] * p0 + d0[:, None] * q0
        u /= np.sqrt(1.0 + a0**2 + d0**2)[:, None]

        denominator = u @ r1
        a1 = np.rad2deg((u @ p1) / denominator) * deg2mas
        d1 = np.rad2deg((u @ q1) / denominator) * deg2mas

        c = (sin_angle[:, None] * p0 + cos_angle[:, None] * q0 - al_rad[:, None] * r0)
        c /= np.sqrt(1.0 + al_rad**2)[:, None]

        theta1 = np.arctan2(c @ p1, c @ q1)
        w1 = a1 * np.sin(theta1) + d1 * np.cos(theta1)
        z1 = -a1 * np.cos(theta1) + d1 * np.sin(theta1)
        return pd.Series([np.rad2deg(theta1), w1, z1], index=["theta1", "w1", "z1"],)

    df[["theta1", "w1", "z1"]] = df.apply(compute_row, axis=1)

    return df


def compute_new_parallax_factors(df, p0, q0, r0, p1, q1, r1):
    """
    Compute parallax factors in the reference position p0, q0, r0.

    Parameters
    ----------
    df: pandas dataframe
    p0, q0, r0: narray
        Reference triad.
    p1, q1, r1: narray
        Other position triad.

    Returns
    -------
    Pandas dataframe
        Dataframe containg the parallax factors for the given reference position.

    """
    tau_a = 499.004783836156
    af5 = 5

    # Ensure vector arithmetic behaves consistently
    p0 = np.asarray(p0, dtype=float)
    q0 = np.asarray(q0, dtype=float)
    r0 = np.asarray(r0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    r1 = np.asarray(r1, dtype=float)

    # Select only the observation that is eventually stored
    scan_angle = df["scan_pos_angle"].str[af5].to_numpy(dtype=float)
    theta1 = df["theta1"].str[af5].to_numpy(dtype=float)

    scan_angle_rad = np.deg2rad(scan_angle)
    theta1_rad = np.deg2rad(theta1)
    sin_scan_angle = np.sin(scan_angle_rad)
    cos_scan_angle = np.cos(scan_angle_rad)

    parallax_factor_al = df["parallax_factor_al"].to_numpy(dtype=float)
    parallax_factor_ac = df["parallax_factor_ac"].to_numpy(dtype=float)
    delta_t0 = df["obs_time_bary_corr"].to_numpy(dtype=float) / 1e9
    fa0 = (parallax_factor_al * sin_scan_angle - parallax_factor_ac * cos_scan_angle)
    fd0 = (parallax_factor_al * cos_scan_angle + parallax_factor_ac * sin_scan_angle)

    bG_Au = (-fa0[:, None] * p0 - fd0[:, None] * q0 + (delta_t0 / tau_a)[:, None] * r0)
    fa1 = -(bG_Au @ p1)
    fd1 = -(bG_Au @ q1)
    delta_t1 = (bG_Au @ r1) * tau_a
    sin_theta1 = np.sin(theta1_rad)
    cos_theta1 = np.cos(theta1_rad)

    df["fw1"] = fa1 * sin_theta1 + fd1 * cos_theta1
    df["fz1"] = -fa1 * cos_theta1 + fd1 * sin_theta1
    df["delta_t1"] = delta_t1 * 1e9

    return df


def change_ea_ref_position(df_ref, df_other):
    """
    Change the reference position of the data in df_other to df_ref.

    Parameters
    ----------
    df_ref: pandas dataframe
        Dataframe of the epoch astrometry of the refernce source.
    df_other: pandas dataframe
        Dataframe of the epoch astrometry of the other sources.

    Returns
    -------
    Pandas dataframe.
        Dataframe containing the epoch astro of all sources in the reference position.

    """
    sourceid_ref = df_ref.source_id.unique()[0]

    # Create reference triad
    p0, q0, r0 = create_ref_triad(df_ref['ra0'].unique()[0], df_ref['dec0'].unique()[0])

    df_list = [df_ref]

    # Change reference position of the epoch data of sources in sourceids_list
    for sourceid in list(df_other.source_id.unique()):

        df = df_other[df_other.source_id == sourceid].copy()
        # Create triads for the other sources
        p, q, r = create_ref_triad(df['ra0'].unique()[0], df['dec0'].unique()[0])
        # Compute new ref positions
        df = compute_new_ref_position(df, p, q, r, p0, q0, r0)
        # Compute new parallax factors
        df = compute_new_parallax_factors(df, p, q, r, p0, q0, r0)
        # Dataframe with new reference values
        df_new = dataframe_new_ref(df, sourceid_ref)
        # Add dataframe to a list
        df_list.append(df_new)
        del df_new

    df_all = pd.concat(df_list)
    df_all = df_all.reset_index(drop=True)
    return df_all


def dataframe_new_ref(df, sourceid):
    """
    Help to reformat the dataframe containing the parameters computed in the new reference position.

    Parameters
    ----------
    df: pandas dataframe
        Dataframe.
    sourceid: source id
        Source id.

    Returns
    -------
    Pandas dataframe
        Dataframe with fields properly renamed.

    """
    cols = ['source_id', 'delta_t1', 'w1', 'z1', 'theta1', 'fw1', 'fz1',
            'centroid_pos_error_al', 'colour_factor_al', 'obs_time_tcb', 'used_by_agis_al',
            'agis_source_excess_noise', 'ccd_proc_flags', 'ipd_error_al',
            'nu_eff_used_in_astrometry', 'transit_id', 'ra0', 'dec0']

    df_new_ref = df[cols].copy()
    df_new_ref = df_new_ref.rename(columns={'w1': 'centroid_pos_al',
                                            'z1': 'calculated_pos_ac',
                                            'theta1': 'scan_pos_angle',
                                            'fw1': 'parallax_factor_al',
                                            'fz1': 'parallax_factor_ac',
                                            'delta_t1': 'obs_time_bary_corr'})
    df_new_ref['source_id'] = sourceid
    return df_new_ref


def download_epoch_astro(sourceids_list, retrieval_type='EPOCH_ASTROMETRY', data_release='Gaia DR4',
                         data_server='https://gea.esac.esa.int/', archive_credentials=None):
    """
    Download epoch astrometry data from the Gaia Archive.

    Parameters
    ----------
    sourceids_list: List
        List of source ids for which to download the epoch astrometry.
    retrieval_type: String
        Options are EPOCH_ASTROMETRY, EPOCH_ASTROMETRY_CROWDED_FIELD, EPOCH_ASTROMETRY_BRIGHT.
    data_server: String
        Data server to be use. Default: https://gea.esac.esa.int/.
    archive_credentials: String
        Path to the credentials file location for authenticated users.

    Returns
    -------
    Pandas dataframe
        Dataframe

    """
    if (data_server != 'https://gea.esac.esa.int/') or (archive_credentials is not None):
        Gaia = GaiaClass(gaia_tap_server=data_server, gaia_data_server=data_server)
        Gaia.login(credentials_file=archive_credentials)
    else:
        Gaia = Gaia()

    ea = Gaia.load_data(ids=sourceids_list, data_release=data_release,
                        retrieval_type=retrieval_type, format='csv',
                        data_structure='DATAMODEL_GAIA')

    if len(ea) == 1:
        df = arrange_downloded_ea(ea)
    else:
        dictios = [{key: value} for key, value in ea.items()]
        df = pd.concat([arrange_downloded_ea(ea) for ea in dictios])
    return df


def arrange_downloded_ea(ea):
    """
    Arrange the data downloded from the Archive to ease computations in fields containing series.

    Parameters
    ----------
    ea: pandas dataframe
        Dataframe as downloded from the Gaia Archive.

    Returns
    -------
    Pandas dataframe
        Dataframe with some datatypes modified.

    """
    epoch_astro = pd.concat([v[0].to_pandas() for v in ea.values()])
    columns = ['source_id', 'obs_time_bary_corr', 'centroid_pos_al', 'centroid_pos_error_al']
    columns += ['scan_pos_angle', 'parallax_factor_al', 'colour_factor_al', 'obs_time_tcb', 'used_by_agis_al']
    columns += ['agis_source_excess_noise', 'ccd_proc_flags', 'ipd_error_al', 'nu_eff_used_in_astrometry']
    columns += ['calculated_pos_ac', 'parallax_factor_ac', 'transit_id', 'ra0', 'dec0']
    df = epoch_astro[columns].copy()

    for col in df.select_dtypes(include=['object', 'string']):
        df[col] = df[col].str.replace('(', '[', regex=False).str.replace(')', ']', regex=False)
        df[col] = df[col].apply(lambda x: np.array(eval(x)))
    return df
