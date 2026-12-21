"""Freeze the times from Kuan Butts's original AC Transit walkthrough."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo

TABLES = {
    'agency.txt': 'agency_name,agency_url,agency_timezone\n'
                  'AC Transit,https://www.actransit.org,America/Los_Angeles\n',
    'routes.txt': 'route_id,route_short_name,route_long_name,route_type\n51A,51A,,3\n1T,1T,,3\n',
    'trips.txt': 'route_id,service_id,trip_id\n51A,walkthrough,51A-example\n1T,walkthrough,1T-example\n',
    'stops.txt': 'stop_id,stop_name,stop_lat,stop_lon\n'
                 'santa-clara-mozart,Santa Clara Av & Mozart St,37.770,-122.257\n'
                 '51a-alight,Transfer from 51A,37.798,-122.276\n'
                 '1t-board,Board the 1T,37.798,-122.273\n'
                 '10th-avenue-sb,10th Avenue SB,37.791,-122.252\n',
    'stop_times.txt': 'trip_id,arrival_time,departure_time,stop_id,stop_sequence\n'
                      '51A-example,08:37:00,08:37:00,santa-clara-mozart,1\n'
                      '51A-example,08:49:00,08:49:00,51a-alight,2\n'
                      '1T-example,08:56:00,08:56:00,1t-board,1\n'
                      '1T-example,09:03:00,09:03:00,10th-avenue-sb,2\n',
    'calendar_dates.txt': 'service_id,date,exception_type\nwalkthrough,20200908,1\n',
}

if __name__ == '__main__':
    with ZipFile(Path(__file__).with_name('ac_transit_walkthrough.zip'), 'w') as archive:
        for filename, content in sorted(TABLES.items()):
            archive.writestr(ZipInfo(filename), content)
