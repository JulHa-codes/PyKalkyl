"""M28 finance, mapping and predictive-maintenance commands."""

from . import finance_bonds_m28 as bonds
from . import finance_dates_m28 as dates
from . import finance_map_m28 as mapping
from . import finance_pm_m28 as pm
from . import finance_tech_m28 as tech


def numeric_finance_m28_groups():
    return {
        "Financial": (
            dates.days360, dates.days360e, dates.days360isda, dates.days360psa, dates.days365,
            dates.daysact, dates.daysdif, dates.daysadd, dates.yearfrac, dates.yeardays,
            dates.isbusday, dates.busdate, dates.fbusdate, dates.lbusdate, dates.busdays,
            dates.datemnth, dates.thirdwednesday, dates.datewrkdy,
            dates.cpncount, dates.cpndaten, dates.cpndatep, dates.cpndaysn, dates.cpndaysp, dates.cpnpersz,
            bonds.bndprice, bonds.bndyield, bonds.bnddurp, bonds.bnddury, bonds.bndconvp, bonds.bndconvy,
            bonds.cfamounts, bonds.cfdates, bonds.cftimes, bonds.acrubond,
            bonds.prdisc, bonds.ylddisc, bonds.fvdisc, bonds.prmat, bonds.yldmat,
            bonds.tbillprice, bonds.tbillyield, bonds.beytbill, bonds.tbilldisc2yield, bonds.tbillyield2disc,
            bonds.payper, bonds.amortize, bonds.xirr, bonds.dec2thirtytwo, bonds.thirtytwo2dec,
            bonds.blkprice, bonds.blkimpv, bonds.binprice,
            tech.tick2ret, tech.ret2tick, tech.lpm, tech.portvrisk,
            tech.movavg, tech.bollinger, tech.macd, tech.rsindex, tech.stochosc, tech.willpctr,
            tech.adline, tech.chaikosc, tech.medprice, tech.typprice, tech.wclose,
            tech.negvolidx, tech.posvolidx, tech.prcroc, tech.volroc, tech.pvtrend,
        ),
        "Mapping": (
            mapping.ecef2aer, mapping.aer2ecef, mapping.ecef2nedv, mapping.ned2ecefv,
            mapping.areaquad, mapping.areaint, mapping.ingeoquad, mapping.circcirc, mapping.linecirc,
            mapping.track2, mapping.scircle1, mapping.scircle2, mapping.meridianarc, mapping.rcurve,
            mapping.ispolycw, mapping.poly2cw, mapping.poly2ccw, mapping.polyxpoly, mapping.changem,
            mapping.interpm, mapping.utmzone, mapping.unitsratio, mapping.validateLengthUnit,
            mapping.toDegrees, mapping.toRadians, mapping.fromDegrees, mapping.fromRadians,
            mapping.removeExtraNanSeparators, mapping.polysplit, mapping.polyjoin,
            mapping.closePolygonParts, mapping.isShapeMultipart,
        ),
        "Predictive maintenance": (
            pm.phaseSpaceReconstruction, pm.approximateEntropy, pm.lyapunovExponent,
            pm.monotonicity, pm.prognosability, pm.trendability, pm.matrixProfile, pm.distanceProfile,
        ),
    }
