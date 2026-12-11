"""Registration of the extended numeric toolbox commands."""

from . import control_equations
from . import control_models
from . import control_response
from . import image_color
from . import image_neighborhood
from . import image_quality
from . import image_segmentation
from . import optimization_search
from . import signal_filter_structure
from . import signal_fir
from . import signal_iir
from . import signal_transforms
from . import signal_window_extensions
from . import spline_tools
from . import statistical_fit
from . import statistical_probability
from . import statistical_tests


def numeric_toolbox_groups():
    return {
        "Signal processing": (
            signal_iir.buttord, signal_iir.cheb1ord, signal_iir.cheb2ord, signal_iir.ellipord,
            signal_iir.buttap, signal_iir.cheb1ap, signal_iir.cheb2ap, signal_iir.ellipap,
            signal_iir.besselap, signal_iir.besself, signal_iir.bilinear, signal_iir.impinvar,
            signal_iir.lp2lp, signal_iir.lp2hp, signal_iir.lp2bp, signal_iir.lp2bs,
            signal_filter_structure.zp2sos, signal_filter_structure.sos2zp,
            signal_filter_structure.tf2sos, signal_filter_structure.sos2tf,
            signal_filter_structure.filtic, signal_filter_structure.filtord,
            signal_filter_structure.islinphase, signal_filter_structure.isminphase,
            signal_filter_structure.ismaxphase, signal_filter_structure.isallpass, signal_fir.fir2,
            signal_fir.firls, signal_fir.firpm, signal_fir.sgolay, signal_fir.sgolayfilt,
            signal_transforms.dct, signal_transforms.idct, signal_transforms.gauspuls,
            signal_transforms.sawtooth, signal_transforms.square, signal_transforms.diric,
            signal_transforms.sinc, signal_transforms.hampel, signal_transforms.envelope,
            signal_transforms.rms, signal_transforms.db2mag, signal_transforms.mag2db,
            signal_window_extensions.nuttallwin, signal_window_extensions.bohmanwin,
            signal_window_extensions.triang, signal_window_extensions.chebwin,
            signal_window_extensions.taylorwin, signal_window_extensions.parzenwin,
            signal_window_extensions.barthannwin,
        ),
        "Image processing": (
            image_neighborhood.entropy, image_neighborhood.entropyfilt, image_neighborhood.rangefilt,
            image_neighborhood.stdfilt, image_neighborhood.ordfilt2, image_neighborhood.imboxfilt,
            image_neighborhood.imboxfilt3, image_neighborhood.imgaussfilt3, image_neighborhood.wiener2,
            image_neighborhood.integralImage, image_neighborhood.integralImage3,
            image_neighborhood.integralBoxFilter, image_neighborhood.integralBoxFilter3,
            image_neighborhood.imsharpen, image_color.im2gray, image_color.rgb2ycbcr,
            image_color.ycbcr2rgb, image_color.rgb2lab, image_color.lab2rgb, image_color.rgb2xyz,
            image_color.xyz2rgb, image_color.xyz2lab, image_color.lab2xyz, image_color.rgb2lin,
            image_color.lin2rgb, image_color.im2int16, image_color.im2bw, image_segmentation.imquantize,
            image_segmentation.multithresh, image_segmentation.otsuthresh,
            image_segmentation.adaptthresh, image_segmentation.bwboundaries,
            image_segmentation.bwselect, image_segmentation.bwmorph, image_segmentation.imextendedmin,
            image_segmentation.imhmax, image_segmentation.imhmin, image_segmentation.imimposemin,
            image_quality.imabsdiff, image_quality.imadd, image_quality.imsubtract,
            image_quality.immultiply, image_quality.imdivide, image_quality.imlincomb,
            image_quality.immse, image_quality.psnr, image_quality.ssim, image_quality.dice,
            image_quality.jaccard, image_quality.labeloverlay,
        ),
        "Statistics": (
            statistical_probability.betapdf, statistical_probability.betacdf,
            statistical_probability.betainv, statistical_probability.betarnd,
            statistical_probability.gampdf, statistical_probability.gamrnd,
            statistical_probability.lognpdf, statistical_probability.logncdf,
            statistical_probability.logninv, statistical_probability.lognrnd,
            statistical_probability.wblpdf, statistical_probability.wblcdf,
            statistical_probability.wblinv, statistical_probability.wblrnd,
            statistical_probability.evpdf, statistical_probability.evcdf, statistical_probability.evinv,
            statistical_probability.evrnd, statistical_probability.raylpdf,
            statistical_probability.raylcdf, statistical_probability.raylinv,
            statistical_probability.raylrnd, statistical_probability.geopdf,
            statistical_probability.geocdf, statistical_probability.geoinv,
            statistical_probability.geornd, statistical_probability.nbinpdf,
            statistical_probability.nbincdf, statistical_probability.nbininv,
            statistical_probability.nbinrnd, statistical_probability.binoinv,
            statistical_probability.binornd, statistical_probability.poissinv,
            statistical_probability.poissrnd, statistical_probability.chi2rnd,
            statistical_probability.trnd, statistical_probability.frnd, statistical_fit.normfit,
            statistical_fit.expfit, statistical_fit.unifit, statistical_fit.wblfit,
            statistical_fit.lognfit, statistical_fit.ecdf, statistical_tests.kstest,
            statistical_tests.kstest2, statistical_tests.signtest, statistical_tests.jbtest,
            statistical_tests.vartest, statistical_tests.vartest2, statistical_tests.crosstab,
        ),
        "Control system": (
            control_equations.lyap, control_equations.dlyap, control_equations.lyapchol,
            control_equations.care, control_equations.dare, control_equations.icare,
            control_equations.idare, control_models.isproper, control_models.issiso,
            control_models.isct, control_models.isdt, control_models.isstatic, control_models.order,
            control_models.ss2ss, control_models.ctrbf, control_models.obsvf, control_models.gram,
            control_models.balreal, control_models.minreal, control_models.pid, control_models.pidstd,
            control_models.d2c, control_response.damp, control_response.pzmap, control_response.nichols,
            control_response.nyquist, control_response.sigma, control_response.bandwidth,
            control_response.margin, control_response.pade,
        ),
        "Curve fitting": (
            spline_tools.brk2knt, spline_tools.knt2brk, spline_tools.augknt, spline_tools.aveknt,
            spline_tools.aptknt, spline_tools.spcol, spline_tools.spmak, spline_tools.ppmak,
            spline_tools.spap2, spline_tools.spcrv, spline_tools.fnrfn, spline_tools.fnzeros,
            spline_tools.fnxtr, spline_tools.fncmb,
        ),
        "Optimization": (
            optimization_search.fgoalattain, optimization_search.fminimax,
        ),
        "Global optimization": (
            optimization_search.patternsearch, optimization_search.ga,
            optimization_search.particleswarm, optimization_search.simulannealbnd,
        ),
    }
