"""Map a free-text location to an Adzuna country code.

Adzuna only covers some countries. If we cannot tell the country we return
None and the clarify step asks the user, rather than silently guessing.
"""

from __future__ import annotations

import re

ADZUNA_COUNTRIES = {
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in",
    "it", "jp", "mx", "nl", "nz", "no", "pl", "se", "sg", "za", "dk",
}

# Lower-cased place name -> country code. City and region names only; long
# enough to cover common spoken requests without being a geocoder.
_PLACES: dict[str, str] = {
    # India
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in",
    "delhi": "in", "new delhi": "in", "hyderabad": "in", "pune": "in",
    "chennai": "in", "kolkata": "in", "noida": "in", "gurgaon": "in",
    "gurugram": "in", "ahmedabad": "in", "jaipur": "in", "kochi": "in",
    # United States
    "usa": "us", "us": "us", "united states": "us", "america": "us",
    "texas": "us", "austin": "us", "dallas": "us", "houston": "us",
    "california": "us", "san francisco": "us", "los angeles": "us",
    "new york": "us", "nyc": "us", "seattle": "us", "boston": "us",
    "chicago": "us", "remote us": "us", "indianapolis": "us",
    # United Kingdom
    "uk": "gb", "united kingdom": "gb", "england": "gb", "london": "gb",
    "manchester": "gb", "edinburgh": "gb", "birmingham": "gb",
    # Canada
    "canada": "ca", "toronto": "ca", "vancouver": "ca", "montreal": "ca",
    # Australia / NZ
    "australia": "au", "sydney": "au", "melbourne": "au", "brisbane": "au",
    "new zealand": "nz", "auckland": "nz",
    # Europe
    "germany": "de", "berlin": "de", "munich": "de", "france": "fr",
    "paris": "fr", "netherlands": "nl", "amsterdam": "nl", "spain": "es",
    "madrid": "es", "barcelona": "es", "italy": "it", "milan": "it",
    "switzerland": "ch", "zurich": "ch", "austria": "at", "vienna": "at",
    "belgium": "be", "brussels": "be", "poland": "pl", "warsaw": "pl",
    "sweden": "se", "stockholm": "se", "norway": "no", "oslo": "no",
    "denmark": "dk", "copenhagen": "dk",
    # Rest
    "singapore": "sg", "japan": "jp", "tokyo": "jp", "brazil": "br",
    "sao paulo": "br", "mexico": "mx", "south africa": "za",
    "johannesburg": "za", "cape town": "za",
}


def infer_country(location: str) -> str | None:
    """Return an Adzuna country code for a location string, or None."""
    if not location:
        return None
    text = location.lower().strip()
    if text in _PLACES:
        return _PLACES[text]
    # Match the longest place name on word boundaries, so
    # "Austin, Texas" resolves via "texas" but "Indianapolis" is not "India".
    for place in sorted(_PLACES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(place)}\b", text):
            code = _PLACES[place]
            return code if code in ADZUNA_COUNTRIES else None
    return None
