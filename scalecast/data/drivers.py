"""One physical-field interface for fixed-cycle Pangu, GraphCast and HRES forecasts."""

from .schema import DRIVERS


class Driver:
    """Use aligned fields directly or interpolate between consecutive 6 h endpoints."""

    def __init__(self, source, driver, initialization, max_lead):
        if source.kind != "forcing" or driver not in DRIVERS or driver != source.driver:
            raise ValueError(f"Expected {driver} forcing, got {source.kind} from {source.driver}")
        if source.initialization != initialization:
            raise ValueError("Forcing and initial state must share the same initialization")
        if max_lead not in range(3, 73, 3):
            raise ValueError("max_lead must be a multiple of 3 in [3, 72]")
        if source.lead_hours[-1] < max_lead:
            raise ValueError(f"Forcing cannot cover +{max_lead} h without extrapolation")
        self.source = source
        self.cadence = 3 if 3 in source.lead_hours else 6
        self.leads = range(3, max_lead + 1, 3)

    def __iter__(self):
        if self.cadence == 3:
            for lead in self.leads:
                yield lead, self.source.at(lead)
            return

        lower = self.source.at(0)
        for lead in self.leads:
            if lead % 6:
                upper = self.source.at(lead + 3)
                yield lead, lower * 0.5 + upper * 0.5
                lower = upper
            else:
                yield lead, lower
