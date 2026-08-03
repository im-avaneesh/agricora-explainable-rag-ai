import os

TRUSTED_DOMAINS = {
    "TIER_1": {
        "type": "🟢 Government of India",
        "domains": [
            "icar.gov.in",
            "iari.res.in",
            "kvk.icar.gov.in",
            "agriwelfare.gov.in",
            "ppqs.gov.in",
            "niphm.gov.in",
            "nhb.gov.in"
        ]
    },
    "TIER_2": {
        "type": "🟢 Agricultural University",
        "domains": [
            "tnau.ac.in",
            "uasbangalore.edu.in",
            "uasd.edu",
            "pau.edu",
            "kau.in",
            "angrau.ac.in",
            "gbpuat.ac.in",
            "ouat.nic.in",
            "bckv.edu.in",
            "rpcau.ac.in"
        ]
    },
    "TIER_3": {
        "type": "🟢 International Research Organization",
        "domains": [
            "fao.org",
            "cgiar.org",
            "cabi.org",
            "irri.org",
            "cimmyt.org",
            "usda.gov",
            "ipm.ucanr.edu",
            "extension.psu.edu",
            "extension.umn.edu",
            "cce.cornell.edu",
            "canr.msu.edu"
        ]
    }
}

NETWORK_TIMEOUT = 5 # seconds
CACHE_DURATION_HOURS = 24
