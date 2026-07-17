
from pathlib import Path
from typing import Any
import warnings

import numpy as np

import xarray as xr

from zaphod._zaphod import (Grib2Key as _Grib2Key, 
                            Grib2File as _Grib2File,
                            Grib2Field as _Grib2Field,
                            ParameterNotInMessage)


class Grib2Key:
    _opts: dict[str, Any]

    def __init__(self, **opts: dict[str, Any]):
        self._opts = opts

    def get_g2key(self) -> _Grib2Key:
        key = _Grib2Key()

        if ('discipline' in self._opts and type(self._opts['discipline']) == str and
            'param_category' in self._opts and type(self._opts['param_category']) == str and
            'param' in self._opts and type(self._opts['param']) == str):

            # Get disc/cat/param
            disc = self._opts.pop('discipline')
            cat = self._opts.pop('param_category')
            param = self._opts.pop('param')

            key = key.with_disc_cat_param(disc, cat, param)

        for k, v in self._opts.items():
            func_name = f'and_{k}'
            if func_name not in dir(_Grib2Key):
                warnings.warn(f"Ignoring unknown key {k}")
                continue

            key = key.__getattribute__(func_name)(v)

        return key


def field_to_dataarray(field: _Grib2Field):
    xs = field.get_xs()
    ys = field.get_ys()
    data = field.get_data()

    try:
        level = field.get_level()
    except ParameterNotInMessage:
        level = field.get_layer().bottom

    init_dt = field.init_datetime()
    valid_dt = field.valid_datetime()
    fcst = field.fcst_time()

    i_coord = 'longitude' if field.get_proj_type() == 'latlon' else 'x'
    j_coord = 'latitude' if field.get_proj_type() == 'latlon' else 'y'
    t_coord = 'valid_time'

    coords = {
        'init_time': np.datetime64(init_dt),
        'valid_time': (t_coord, [np.datetime64(valid_dt)]),
        'fcst': (t_coord, [np.timedelta64(int(fcst.total_seconds()), 's')]),
        i_coord: xs, 
        j_coord: ys,
        level.coordinate.lower().replace(' ', '_'): level.level
    }

    if field.get_proj_type() != 'latlon':
        lons, lats = field.get_lonlats()

        coords['longitude'] = ((j_coord, i_coord), lons)
        coords['latitude'] = ((j_coord, i_coord), lats)

    return xr.DataArray(data[np.newaxis], dims=(t_coord, j_coord, i_coord), coords=coords,
                        name=field.noaa_abbreviation())


class Grib2File:
    _g2f: _Grib2File

    def __init__(self, g2f: _Grib2File):
        self._g2f = g2f

    def get_fields(self, keys: list[Grib2Key]):
        g2keys = [k.get_g2key() for k in keys]
        g2fields = self._g2f.get_fields(g2keys)

        return [field_to_dataarray(field) for field in g2fields]

    @classmethod
    def scan_file(self, fname: Path | str):
        return Grib2File(_Grib2File.scan_file(str(fname)))
