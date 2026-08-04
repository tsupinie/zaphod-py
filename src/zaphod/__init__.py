
from pathlib import Path
from typing import Any, Hashable
import warnings

import numpy as np

import xarray as xr

from zaphod._zaphod import (Grib2Key as _Grib2Key, 
                            Grib2File as _Grib2File,
                            Grib2Field as _Grib2Field,
                            ParameterNotInMessage)

type CoordCacheKey = tuple[tuple[str, str], ...]
_COORD_CACHE: dict[CoordCacheKey, dict[Hashable, xr.DataArray]] = {}

class Grib2Key:
    _opts: dict[str, Any]

    def __init__(self, **opts: dict[str, Any]):
        self._opts = opts

    def get_g2key(self) -> _Grib2Key:
        key = _Grib2Key()

        if ('discipline' in self._opts and type(self._opts['discipline']) == str and
            'category' in self._opts and type(self._opts['category']) == str and
            'param' in self._opts and type(self._opts['param']) == str):

            # Get disc/cat/param
            disc = self._opts.pop('discipline')
            cat = self._opts.pop('category')
            param = self._opts.pop('param')

            key = key.with_disc_cat_param(disc, cat, param)
        elif ('discipline' in self._opts and type(self._opts['discipline']) == str and
            'category' in self._opts and type(self._opts['category']) == str):

            # Get disc/cat/param
            disc = self._opts.pop('discipline')
            cat = self._opts.pop('category')

            key = key.with_disc_cat(disc, cat)

        for k, v in self._opts.items():
            func_name = f'and_{k}'
            if func_name not in dir(_Grib2Key):
                warnings.warn(f"Ignoring unknown key {k}")
                continue

            key = key.__getattribute__(func_name)(v)

        return key


def field_to_coord_cache_key(field: _Grib2Field) -> CoordCacheKey:
    attrs = {'proj': field.get_proj_type()}
    attrs.update(field.get_proj_parameters())
    return tuple(attrs.items())


def field_to_dataarray(field: _Grib2Field, coord_cache: dict[CoordCacheKey, dict[Hashable, xr.DataArray]]):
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

    attrs = {}
    data_units = field.get_data_units()
    if data_units != 'unknown':
        attrs['units'] = data_units

    attrs['projection'] = field.get_proj_type()
    attrs.update(field.get_proj_parameters())

    coords = {
        'init_time': np.datetime64(init_dt),
        'valid_time': (t_coord, [np.datetime64(valid_dt)]),
        'fcst': (t_coord, [np.timedelta64(int(fcst.total_seconds()), 's')]),
        level.coordinate.lower().replace(' ', '_'): level.level
    }

    coord_cache_key = field_to_coord_cache_key(field)

    if coord_cache_key not in coord_cache:
        xs = field.get_xs()
        ys = field.get_ys()

        coords_ = {
            i_coord: xs,
            j_coord: ys
        }

        if field.get_proj_type() != 'latlon':
            lons, lats = field.get_lonlats()

            coords_['longitude'] = ((j_coord, i_coord), lons)
            coords_['latitude'] = ((j_coord, i_coord), lats)

        coord_cache[coord_cache_key] = coords_
    else:
        coords_ = coord_cache[coord_cache_key]

    coords.update(coords_)

    return xr.DataArray(data[np.newaxis], dims=(t_coord, j_coord, i_coord), coords=coords, attrs=attrs,
                        name=field.noaa_abbreviation())


class Grib2File:
    _g2f: _Grib2File

    def __init__(self, g2f: _Grib2File):
        self._g2f = g2f

    def get_fields(self, keys: list[Grib2Key]):
        g2keys = [k.get_g2key() for k in keys]
        g2fields = self._g2f.get_fields(g2keys)

        return [field_to_dataarray(field, _COORD_CACHE) for field in g2fields]

    @classmethod
    def scan_file(self, fname: Path | str):
        return Grib2File(_Grib2File.scan_file(str(fname)))
