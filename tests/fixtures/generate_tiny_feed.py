"""Regenerate the deterministic tiny GTFS ZIP used by the offline tests."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo

TABLES = {
    'agency.txt': 'agency_id,agency_name,agency_url,agency_timezone\n'
                  '01,Tiny Transit,https://example.org,America/Los_Angeles\n',
    'routes.txt': 'route_id,agency_id,route_short_name,route_long_name,route_type\n'
                  '01,01,1,Regular,3\n02,01,2,Exception,3\n03,01,3,Inactive,3\n',
    'stops.txt': 'stop_id,stop_name,stop_lat,stop_lon\n'
                 '001,First,37.8000,-122.2700\n002,Middle,37.8010,-122.2700\n'
                 '003,Last,37.8020,-122.2700\n004,Other,37.8010,-122.2710\n',
    'trips.txt': 'route_id,service_id,trip_id,direction_id\n'
                 '01,01,001,0\n01,01,002,0\n02,02,003,\n03,03,004,1\n',
    'stop_times.txt': 'trip_id,arrival_time,departure_time,stop_id,stop_sequence\n'
                      '001,06:55:00,06:55:00,001,1\n001,,,002,2\n'
                      '001,07:15:00,07:15:00,003,3\n'
                      '002,07:05:00,07:05:00,001,1\n002,07:15:00,07:15:00,002,2\n'
                      '002,07:25:00,07:25:00,003,3\n'
                      '003,24:01:00,24:01:00,004,1\n003,24:02:30,24:02:30,003,2\n'
                      '004,07:00:00,07:00:00,001,1\n004,07:01:00,07:01:00,004,2\n',
    'calendar.txt': 'service_id,monday,tuesday,wednesday,thursday,friday,saturday,'
                    'sunday,start_date,end_date\n01,1,1,1,0,0,0,0,20250106,20250108\n',
    'calendar_dates.txt': 'service_id,date,exception_type\n01,20250108,2\n02,20250108,1\n',
}


def write_fixture(path):
    with ZipFile(path, 'w') as archive:
        for filename, contents in sorted(TABLES.items()):
            # The default ZipInfo date is 1980-01-01, independent of the run time.
            archive.writestr(ZipInfo(filename), contents)


if __name__ == '__main__':
    write_fixture(Path(__file__).with_name('tiny_gtfs.zip'))
