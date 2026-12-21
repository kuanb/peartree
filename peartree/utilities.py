import datetime as dt
import logging as lg
import os
import unicodedata

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Point

from . import settings
from .archive import graph_from_zip as graph_from_zip
from .archive import save_graph_to_zip as save_graph_to_zip


def get_logger(level=None,
               name=None,
               filename=None):
    # Taken from OSMnx's utils.py file, see log comments
    # for link to version from which these methods were taken

    if level is None:
        level = settings.log_level
    if name is None:
        name = settings.log_name
    if filename is None:
        filename = settings.log_filename

    logger = lg.getLogger(name)

    # if a logger with this name is not already set up
    if not getattr(logger, 'handler_set', None):

        # get today's date and construct a log filename
        todays_date = dt.datetime.today().strftime('%Y_%m_%d')
        log_filename = '{}/{}_{}.log'.format(
            settings.logs_folder, filename, todays_date)

        # if the logs folder does not already exist, create it
        if not os.path.exists(settings.logs_folder):
            os.makedirs(settings.logs_folder)

        # create file handler and log formatter and set them up
        handler = lg.FileHandler(log_filename, encoding='utf-8')
        formatter = lg.Formatter(
            '%(asctime)s %(levelname)s %(name)s %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.handler_set = True

    return logger


def config(log_console=settings.log_console):
    # Taken from OSMnx's utils.py file, see log comments
    # for link to version from which these methods were taken

    # Set each global variable to the passed-in parameter value
    settings.log_console = log_console

    # if logging is turned on, log that we are configured
    if settings.log_file or settings.log_console:
        log('Configured peartree')


def make_str(value):
    # This method should I ever want to support Python 2.x
    try:
        # For python 2.x compatibility, use unicode
        return unicode(value)
    except NameError:
        # Python 3.x has no unicode type, so if error, use str type
        return str(value)


def log(message: str, level=None, name=None, filename=None):
    # Same function, taken from OSMnx's log utility
    # Link: https://github.com/gboeing/osmnx/blob/
    #       0f284ae78ccbf732f5550f96d0deebe287dab115/osmnx/utils.py#L95

    if level is None:
        level = settings.log_level
    if name is None:
        name = settings.log_name
    if filename is None:
        filename = settings.log_filename

    # If logging to file is turned on
    if settings.log_file:
        # Get the current logger (or create a new one, if none), then log
        # message at requested level
        logger = get_logger(level=level, name=name, filename=filename)
        if level == lg.DEBUG:
            logger.debug(message)
        elif level == lg.INFO:
            logger.info(message)
        elif level == lg.WARNING:
            logger.warning(message)
        elif level == lg.ERROR:
            logger.error(message)

    # If logging to console is turned on, convert message to ascii and print to
    # the console
    if settings.log_console:
        # Convert message to ascii for console display so it doesn't break
        # windows terminals
        str_msg = make_str(message)
        normalized = unicodedata.normalize('NFKD', str_msg)
        encoded = normalized.encode('ascii', errors='replace')
        decoded = encoded.decode()
        print(decoded)


def generate_nodes_df_from_graph(G: nx.MultiDiGraph) -> pd.DataFrame:
        # Extract the nodes from the graph, with attributes
    nodes_rows = []
    for node_id, node in G.nodes(data=True):
        nodes_rows.append({
            'id': node_id,
            'boarding_cost': node['boarding_cost'],
            'modes': node['modes'],
            'x': node['x'],
            'y': node['y']})

    # Roll up node rows into a DataFrame
    return pd.DataFrame(nodes_rows, columns=['id', 'boarding_cost', 'modes', 'x', 'y'])


def generate_nodes_gdf_from_graph(
        G: nx.MultiDiGraph,
        to_epsg_crs=None) -> gpd.GeoDataFrame:
    temp_df = generate_nodes_df_from_graph(G)

    # Convert the x/y coordiantes to shapes
    xys_zipped = zip(temp_df['x'], temp_df['y'])
    points_as_sh = [Point(x, y) for x, y in xys_zipped]
    temp_gdf = gpd.GeoDataFrame(temp_df, geometry=points_as_sh)
    temp_gdf.crs = G.graph.get('crs', 'EPSG:4326')

    if to_epsg_crs is not None:
        temp_gdf = temp_gdf.to_crs(epsg=to_epsg_crs)

    return temp_gdf


def generate_edges_df_from_graph(G: nx.MultiDiGraph) -> pd.DataFrame:
    # Extract the nodes from the graph, with attributes
    edges_rows = []
    for from_id, to_id, edge in G.edges(data=True):
        edges_rows.append({
            'from': from_id,
            'to': to_id,
            'length': edge['length'],
            'mode': edge['mode']})

    # Roll up node rows into a DataFrame
    edges_df = pd.DataFrame(edges_rows)

    # Make sure that the column order is consistent
    edges_df = edges_df[['from', 'to', 'length', 'mode']]
    return edges_df
