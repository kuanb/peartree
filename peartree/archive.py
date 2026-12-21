"""Portable, versioned ZIP archives for directed multigraphs."""

from ast import literal_eval
import csv
import io
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import networkx as nx
import numpy as np
from pyproj import CRS
from pyproj.exceptions import CRSError
from shapely import from_wkb, to_wkb
from shapely.errors import GEOSException
from shapely.geometry.base import BaseGeometry


def _encode(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, tuple):
        return {'tuple': [_encode(item) for item in value]}
    if isinstance(value, dict):
        return {'mapping': [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, BaseGeometry):
        return {'geometry': to_wkb(value, hex=True)}
    if isinstance(value, CRS):
        return {'crs': value.to_wkt()}
    raise TypeError(f'Graph ZIP cannot encode {type(value).__name__} values.')


def _decode(value):
    if isinstance(value, float) and not isfinite(value):
        raise ValueError('Graph archives require finite numeric values.')
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {'tuple'}:
        return tuple(_decode(item) for item in value['tuple'])
    if set(value) == {'mapping'}:
        return {_decode(k): _decode(v) for k, v in value['mapping']}
    if set(value) == {'geometry'}:
        return from_wkb(value['geometry'])
    if set(value) == {'crs'}:
        return CRS.from_wkt(value['crs'])
    raise ValueError('Unrecognized attribute encoding in graph archive.')


def save_graph_to_zip(G, path='peartree_graph.zip'):
    """Save a directed multigraph with node IDs, edge keys and attributes.

    Supported values include finite JSON scalars, lists, tuples, mappings,
    Shapely geometries and pyproj CRS values. NumPy scalars are stored as
    equivalent Python scalars. IDs and edge keys must decode to hashable values.
    """
    if not G.is_directed() or not G.is_multigraph():
        raise TypeError('A directed multigraph is required.')
    payload = {
        'version': 1,
        'graph': _encode(G.graph),
        'nodes': [_encode((node, data)) for node, data in G.nodes(data=True)],
        'edges': [_encode(row) for row in G.edges(keys=True, data=True)],
    }
    content = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix='.zip', delete=False) as stream:
            temporary = Path(stream.name)
            with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
                archive.writestr('graph.json', content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_graph(payload):
    if not isinstance(payload, dict):
        raise ValueError('Graph archive metadata must be a JSON object.')
    if payload.get('version') != 1:
        raise ValueError(f'Unsupported graph archive version {payload.get("version")!r}.')
    graph = nx.MultiDiGraph()
    attributes = _decode(payload['graph'])
    if (not isinstance(attributes, dict) or not isinstance(payload['nodes'], list)
            or not isinstance(payload['edges'], list)):
        raise ValueError('Graph archive must contain a metadata mapping and node and edge arrays.')
    graph.graph.update(attributes)
    for row in payload['nodes']:
        node, data = _decode(row)
        if node in graph:
            raise ValueError(f'Duplicate node ID {node!r}.')
        graph.add_node(node)
        graph.nodes[node].update(data)
    for row in payload['edges']:
        u, v, key, data = _decode(row)
        if u not in graph or v not in graph:
            raise ValueError('Archive edge references an unknown node.')
        if key is None or graph.has_edge(u, v, key):
            raise ValueError(f'Invalid or duplicate edge key {key!r} for {u!r}, {v!r}.')
        graph.add_edge(u, v, key=key)
        graph.edges[u, v, key].update(data)
    return graph


def _csv_table(archive, name, columns):
    with archive.open(name) as binary, io.TextIOWrapper(binary, encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        missing = columns - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{name} is missing columns {", ".join(sorted(missing))}.')
        yield from reader


def _read_legacy(archive):
    graph = nx.MultiDiGraph(crs='EPSG:4326')
    for row in _csv_table(archive, 'nodes.csv', {'id', 'x', 'y', 'boarding_cost', 'modes'}):
        modes = literal_eval(row['modes']) if row['modes'] else []
        if not isinstance(modes, list):
            raise ValueError('Legacy node modes must be a list.')
        graph.add_node(row['id'], x=float(row['x']), y=float(row['y']),
                       modes=modes, boarding_cost=float(row['boarding_cost']))
    for row in _csv_table(archive, 'edges.csv', {'from', 'to', 'length', 'mode'}):
        u, v = row['from'], row['to']
        if u not in graph or v not in graph:
            raise ValueError('Legacy archive edge references an unknown node.')
        graph.add_edge(u, v, length=float(row['length']), mode=row['mode'])
    return graph


def graph_from_zip(path_to_zip_file):
    """Read the versioned archive or the legacy nodes.csv/edges.csv format."""
    try:
        with ZipFile(path_to_zip_file) as archive:
            if 'graph.json' in archive.namelist():
                return _read_graph(json.loads(archive.read('graph.json')))
            return _read_legacy(archive)
    except (BadZipFile, KeyError, TypeError, ValueError, SyntaxError, CRSError, GEOSException) as exc:
        raise ValueError(f'Invalid Peartree graph archive: {exc}') from exc
