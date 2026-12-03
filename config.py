from typing import NamedTuple
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
GIS_DATA_DIR = Path(os.environ.get("GIS_DATA_DIR", 
                                   Path(__file__).parent / "GISDataInput"))
GIS_PROJECTS_DIR = Path(os.environ.get("GIS_PROJECTS_DIR", 
                                       Path(__file__).parent / "GISProjects"))

class Config(NamedTuple):
    """Define VSP parameters."""
    
    length_of_day: int
    start_of_day: str
    t_duration: int
    charge_checkpts: list
    osrm_cache: dict