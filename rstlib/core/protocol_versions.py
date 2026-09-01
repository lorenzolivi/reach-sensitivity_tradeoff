"""Preregistered protocol/certificate version numbers.

Single source of truth, homed in core so the analysis process can stamp
figures with the protocol version without importing experiment drivers.
Values are preregistration-relevant: bump only with a reviewed manuscript
protocol change.
"""

STATIONARITY_CALIBRATION_PROTOCOL_VERSION = 4
RESPONSE_PROTOCOL_VERSION = 8
SELECTION_CHECKPOINT_PROTOCOL_VERSION = 1
EDGE_ATTENUATION_CERTIFICATE_VERSION = 2
