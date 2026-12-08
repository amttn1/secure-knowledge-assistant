"""Chroma telemetry implementation that records nothing.

chromadb 0.5 still calls PostHog when anonymized_telemetry is false, and the
installed PostHog client rejects that call. This implementation is selected
instead so those errors are not logged.
"""

from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class NoTelemetry(ProductTelemetryClient):
    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        return
