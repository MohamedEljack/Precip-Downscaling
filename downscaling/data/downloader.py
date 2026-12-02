import gzip
import os
import tempfile
from datetime import timedelta

import s3fs
import xarray as xr

PRODUCTS = [
    "MultiSensor_QPE_01H_Pass2_00.00",
    "MultiSensor_QPE_01H_Pass1_00.00",
    "RadarOnly_QPE_01H_00.00",
    "PrecipRate_00.00",
]


class MRMSDownloader:

    def __init__(self, output_dir="./mrms_data"):
        self.s3 = s3fs.S3FileSystem(anon=True)
        self.bucket = "noaa-mrms-pds"
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _select_product(self, region):
        for product in PRODUCTS:
            try:
                if self.s3.ls(f"{self.bucket}/{region}/{product}/"):
                    return product
            except Exception:
                continue
        return None

    def download_hourly_precip(self, start_date, end_date, region="CONUS"):
        product = self._select_product(region)
        if product is None:
            raise RuntimeError(f"No MRMS precipitation product found in {self.bucket}/{region}.")

        path = f"{self.bucket}/{region}/{product}/"
        files_downloaded = []
        current_date = start_date

        while current_date <= end_date:
            date_str = current_date.strftime("%Y%m%d")
            try:
                files = self.s3.ls(f"{path}{date_str}/")
                step = max(1, len(files) // 24)
                for remote in files[::step][:24]:
                    local = os.path.join(self.output_dir, os.path.basename(remote))
                    if not os.path.exists(local):
                        self.s3.get(remote, local)
                    files_downloaded.append(local)
            except Exception as e:
                print(f"Error downloading {date_str}: {e}")

            current_date += timedelta(days=1)

        return files_downloaded

    def load_grib_files(self, file_list):
        try:
            import cfgrib
        except ImportError:
            raise ImportError("cfgrib is required. Install with: pip install cfgrib eccodes")

        datasets = []
        temp_files = []

        for file in file_list:
            try:
                if file.endswith(".gz"):
                    with gzip.open(file, "rb") as f_in:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".grib2") as f_out:
                            f_out.write(f_in.read())
                            temp_file = f_out.name
                    temp_files.append(temp_file)
                    ds = xr.open_dataset(temp_file, engine="cfgrib")
                else:
                    ds = xr.open_dataset(file, engine="cfgrib")

                datasets.append(ds.load())
            except Exception as e:
                print(f"Error loading {os.path.basename(file)}: {e}")

        for temp_file in temp_files:
            try:
                os.unlink(temp_file)
            except OSError:
                pass

        if not datasets:
            return None

        return xr.concat(datasets, dim="time")
