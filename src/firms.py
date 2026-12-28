"""Ten listed firms that build data centres or sell the power they run on."""

FIRMS = {
    "EQIX": {"name": "Equinix", "cik": 1101239, "group": "data centres"},
    "DLR": {"name": "Digital Realty", "cik": 1297996, "group": "data centres"},
    "IRM": {"name": "Iron Mountain", "cik": 1020569, "group": "data centres"},
    "APLD": {"name": "Applied Digital", "cik": 1144879, "group": "data centres"},
    "CORZ": {"name": "Core Scientific", "cik": 1839341, "group": "data centres"},
    "CRWV": {"name": "CoreWeave", "cik": 1769628, "group": "data centres"},
    "VST": {"name": "Vistra", "cik": 1692819, "group": "power"},
    "CEG": {"name": "Constellation", "cik": 1868275, "group": "power"},
    "NRG": {"name": "NRG Energy", "cik": 1013871, "group": "power"},
    "TLN": {"name": "Talen Energy", "cik": 1622536, "group": "power"},
}

# The last five fiscal years. Applied Digital's year ends in May, the others' in
# December. Talen (two reports) and CoreWeave (one) have not filed for all five.
FIRST_PERIOD = "2021-12-31"
