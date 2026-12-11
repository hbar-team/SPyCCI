import os, copy, shutil, sh, logging
import numpy as np
from typing import Dict, Optional, Any, Tuple, Union
from tempfile import mkdtemp
from os.path import basename, isfile, join, abspath
from copy import deepcopy

import spycci.config as cfg
from spycci.config import get_ncores
from spycci.systems import System, ReactionPath
from spycci.tools import process_output
from spycci.tools.externalutilities import split_multixyz
from spycci.core.base import Engine
from spycci.core.dependency_finder import locate_orca
from spycci.core.spectroscopy import VibrationalData
from spycci.tools.internaltools import clean_suffix


logger = logging.getLogger(__name__)


class OrcaJobInfo:
    """
    The OrcaJobInfo class is an helper class designed to provide a compact tool to define orca-based quantum chemical
    calculations. The attributes of the class univocally identify a calculation type and can be used to compile orca
    input files.

    Attributes
    ----------
    is_singlet: bool
        If True, the molecule on which the calculation is performed is in a singlet state (If cube is saved also the
        spindensity will be saved).
    solvent: Optional[str]
        The SMD solvent to be used during the calculation.
    opt: bool
        If set to True, will trigger a geometry optimization calculation.
    opt_ts: bool
        If set to True, will trigger a transition-state optimization calculation.
    freq: bool
        If set to True, will trigger a frequency analysis (with analytical/numerical frequencies).
    scan: Optional[str]
        If not None, will encode the scan parameters in string format.
    scan_ts: Optional[str]
        If not None, will encode the transition state scan parameters in string format.
    neb: bool
        If set to True will trigger a NEB calculation.
    constraints: Optional[str]
        If not None, will encode the constraints to be used during the scan or optimization operations.
    invert_constraints: bool
        If set to True, will invert the constraints to be used in the calculation.
    fullscan: bool
        If set to True during scan TS will continue the scan even if the transition state is located.
    cube_dim: Optional[int]
        If set to integer value will trigger the saving of cube files with a equally spaced grid of cube_dim points.
    calc_hess: bool
        If set to True will compute the analytical hessian before the starting of a calculation.
    hirshfeld: bool
        If set to True will trigger the Hirshfeld population analysis
    nearir: bool
        If set to True will trigger the calcuation of overtones and combination bands in the infrared spectrum
    raman: bool
        If set to True, will trigger the polarizability calcualtion outputting also the raman spectra.
    neb_product: Optional[str]
        If not None, will encode the final endopoint to be used in the neb calculation.
    neb_ts_guess: Optional[str]
        In not None, will encode the xyz file to be used as a transition state guess.
    neb_images: Optional[int]
        If set to an integer value, will define the number of images to be used in the neb calculation (endpoints excluded)
    neb_preopt: bool
        If set to True when a NEB calculation is performed, will preoptimize the reactant and product structures.
    """

    def __init__(self) -> None:
        self.__ncores: int = get_ncores()
        self.__maxcore: int = 750
        self.is_singlet: bool = True
        self.solvent: Optional[str] = None
        self.opt: bool = False
        self.opt_ts: bool = False
        self.freq: bool = False
        self.scan: Optional[str] = None
        self.scan_ts: Optional[str] = None
        self.irc: bool = False
        self.neb: bool = False

        self.constraints: Optional[str] = None
        self.invert_constraints: bool = False
        self.fullscan: bool = False

        self.cube_dim: Optional[int] = None

        self.calc_hess: bool = False
        self.hirshfeld: bool = False
        self.nearir: bool = False
        self.raman: bool = False

        self.freq_numeric: bool = False

        self.irc_maxiter: int = 20
        self.irc_hess_mode: int = 0
        self.irc_hess_filename: str = None

        self.neb_product: Optional[str] = None
        self.neb_ts_guess: Optional[str] = None
        self.neb_images: Optional[int] = None
        self.neb_preopt: bool = False

        self.__user_blocks: Dict[str, Dict[str, Any]] = {}

        self.__print_level: Optional[str] = None
        self.__optimization_level: Optional[str] = None
        self.__scf_convergence_level: Optional[str] = None
        self.__scf_convergence_strategy: Optional[str] = None
        self.__neb_mode: str = ''
        self.__irc_method: Optional[str] = None
        self.__irc_direction: str = 'both'
        self.__irc_init_hess: str = 'calc_anfreq'

    def __check_block_update(self, name: str, block: Dict[str, Any]) -> None:
        """
        Check if a given block, parsed by a specific block getter, has overwritten some user
        provided blocks. If yes, rise a warning in the logger.

        Arguments
        ---------
        name: str
            The name of the block to inspect.
        block: Dict[str, Any]
            The parsed block to inspect for variation.
        """
        user_block = self.user_blocks.get(name, {})
        for key, value in user_block.items():
            if key in block and block[key] != value:
                logger.warning(f"User-defined option '{key} {value}' in %{name} overwritten to '{block[key]}' by library options.")

    @property
    def user_blocks(self) -> Dict[str, Dict[str, Any]]:
        return deepcopy(self.__user_blocks)                 # Return deepcopy to avoid edit from other blocks getters

    @user_blocks.setter
    def user_blocks(self, value: Dict[str, Dict[str, Any]]):

        blocks = {}

        # set the user block variable imposing lowercase block-name and keys
        for name, block in value.items():
            blocks[name.lower()] = {}
            for key, value in block.items():
                blocks[name.lower()][key.lower()] = deepcopy(value)

        self.__user_blocks = blocks

    @property
    def geom_block(self) -> Dict[str, Any]:
        """
        Returns the %geom block generated by merging the user provided geometry options with the ones specified by the
        library flags.

        Returns
        -------
        Dict[str, Any]
            The content of the geom block encoded in dictionary format.
        """
        block = {} if "geom" not in self.user_blocks else self.user_blocks["geom"]

        if self.calc_hess is True:
            block["calc_hess"] = "true"

        if self.fullscan is True:
            block["fullscan"] = "true"

        if self.scan is not None:
            block["scan"] = f"{self.scan}  end"

        if self.scan_ts is not None:
            block["scan"] = f"{self.scan_ts}  end"

        if self.constraints is not None:
            block["constraints"] = f"{{ {self.constraints} C }}  end"

        if self.invert_constraints is True:
            block["invertconstraints"] = "true"

        self.__check_block_update("geom", block)
        return block

    @property
    def cpcm_block(self) -> Dict[str, Any]:
        """
        Returns the %cpcm block generated by merging the user provided solvent options with the ones specified by the
        library flags.

        Returns
        -------
        Dict[str, Any]
            The content of the cpcm block encoded in dictionary format.
        """
        block = {} if "cpcm" not in self.user_blocks else self.user_blocks["cpcm"]

        if self.solvent:
            block["smd"] = "true"
            block["smdsolvent"] = f'"{self.solvent}"'

        self.__check_block_update("cpcm", block)
        return block

    @property
    def cosmors_block(self) -> Dict[str, Any]:
        """
        Returns the %cosmors block generated by merging the user provided solvent options with the ones specified by the
        library flags.

        Returns
        -------
        Dict[str, Any]
            The content of the cosmors block encoded in dictionary format.
        """
        block = {} if "cosmors" not in self.user_blocks else self.user_blocks["cosmors"]

        self.__check_block_update("cosmors", block)
        return block

    @property
    def plots_block(self) -> Dict[str, Any]:
        """
        Returns the %plots block generated by merging the user provided plot options with the ones specified by the
        library flags.

        Returns
        -------
        Dict[str, Any]
            The content of the geom block encoded in dictionary format.
        """
        block = {} if "plots" not in self.user_blocks else self.user_blocks["plots"]

        if self.cube_dim is not None:
            block["format"] = "gaussian_cube"
            block["dim1"] = f"{self.cube_dim}"
            block["dim2"] = f"{self.cube_dim}"
            block["dim3"] = f"{self.cube_dim}"
            block['eldens("eldens.cube");'] = ""

            if self.is_singlet is False:
                block['spindens("spindens.cube");'] = ""

        self.__check_block_update("plots", block)
        return block

    @property
    def output_block(self) -> Dict[str, Any]:
        """
        Returns the %output block generated by merging the user provided output options with the ones specified by the
        library flags.

        Returns
        -------
        Dict[str, Any]
            The content of the output block encoded in dictionary format.
        """
        block = {} if "output" not in self.user_blocks else self.user_blocks["output"]

        if self.hirshfeld is True:
            block["print[p_hirshfeld]"] = "1"

        self.__check_block_update("output", block)
        return block

    @property
    def elprop_block(self) -> Dict[str, Any]:
        """
        Returns the %elprop block generated by merging the user provided electronic properties options with the ones
        specified by the library flags.

        Returns
        -------
        Dict[str, Any]
            The content of the elprop block encoded in dictionary format.
        """

        block = {} if "elprop" not in self.user_blocks else self.user_blocks["elprop"]

        if self.raman is True:
            block["polar"] = "1"

        self.__check_block_update("elprop", block)
        return block

    @property
    def neb_block(self) -> Dict[str, Any]:
        """
        Returns the %neb block generated by merging the user provided neb options with the ones specified by the library
        flags.

        Returns
        -------
        Dict[str, Any]
            The content of the neb block encoded in dictionary format.
        """

        block = {} if "neb" not in self.user_blocks else self.user_blocks["neb"]

        if self.neb:
            block["product"] = f'"{self.neb_product}"'

            if self.neb_ts_guess is not None:
                block["ts"] = f'"{self.neb_ts_guess}"'

            if self.neb_images is not None:
                block["nimages"] = self.neb_images

            if self.neb_preopt is True:
                block["preopt"] = "true"

        self.__check_block_update("neb", block)
        return block

    @property
    def irc_block(self) -> Dict[str, Any]:
        """
        Returns the %irc block generated by merging the user provided irc options with the ones specified by the library
        flags.

        Returns
        -------
        Dict[str, Any]
            The content of the irc block encoded in dictionary format.
        """

        block = {} if "irc" not in self.user_blocks else self.user_blocks["irc"]

        if self.irc:

            if self.irc_method is not None:
                block["method"] = f'{self.irc_method}'

            block["maxiter"] = f'{self.irc_maxiter}'
            block["direction"] = f'{self.irc_direction}'
            block["hessmode"] = f'{self.irc_hess_mode}'
            block["inithess"] = f'{self.irc_init_hess}'

            if self.irc_hess_filename:
                block["hess_filename"] = f'{self.irc_hess_filename}'

        self.__check_block_update("irc", block)
        return block

    @property
    def parsed_blocks(self) -> Dict[str, Dict[str, Any]]:
        """
        Returns the dictionary encoding all the blocks to be used in the definition of an orca input file. The function
        merges the user provided options with the ones specified by the library flags.

        Returns
        -------
        Dict[str, Dict[str, Any]]
            The dictionary of dictionaries encoding all the blocks to be used in the orca input file.
        """
        blocks = {}

        if self.geom_block != {}:
            blocks["geom"] = self.geom_block

        if self.cpcm_block != {}:
            blocks["cpcm"] = self.cpcm_block

        if self.cosmors_block != {}:
            blocks["cosmors"] = self.cosmors_block

        if self.plots_block != {}:
            blocks["plots"] = self.plots_block

        if self.output_block != {}:
            blocks["output"] = self.output_block

        if self.elprop_block != {}:
            blocks["elprop"] = self.elprop_block

        if self.neb_block != {}:
            blocks["neb"] = self.neb_block
        
        if self.irc_block != {}:
            blocks["irc"] = self.irc_block

        for key, value in self.user_blocks.items():

            if key not in ["geom", "cpcm", "cosmors","plots", "output", "elprop", "neb", "irc"]:
                blocks[key] = value

        return blocks

    @property
    def ncores(self) -> int:
        """
        The number of cores to be used in the calculation

        Returns
        -------
        int
            The total number of cores
        """
        return self.__ncores

    @ncores.setter
    def ncores(self, value: Optional[int]) -> None:
        self.__ncores = get_ncores() if value is None else value

    @property
    def maxcore(self) -> int:
        """
        The amount of RAM per core to be used in the calculation

        Returns
        -------
        int
            The maxcore value to be used by orca
        """
        return self.__maxcore

    @maxcore.setter
    def maxcore(self, value: Optional[int]) -> None:
        self.__maxcore = 750 if value is None else value

    @property
    def print_level(self) -> Optional[str]:
        """
        The print level to be used during the calculation. The possible values are "MINIPRINT", "SMALLPRINT",
        "NORMALPRINT", "LARGEPRINT".

        Returns
        -------
        str
            The string encoding the print level to be used in the output.
        """
        return self.__print_level

    @print_level.setter
    def print_level(self, value: Optional[str]) -> None:
        if value is not None:
            ACCEPTED_VALUES = [
                "MINIPRINT",
                "SMALLPRINT",
                "NORMALPRINT",
                "LARGEPRINT",
            ]
            if value.upper() not in ACCEPTED_VALUES:
                raise ValueError(
                    f"`{value}` is not a valid optimization level. Must be one of {', '.join(ACCEPTED_VALUES)}"
                )

            self.__print_level = value.upper()

        else:
            self.__print_level = None

    @property
    def optimization_level(self) -> Optional[str]:
        """
        The optimization level to be used during the calculation. The possible values are "VERYTIGHTOPT", "TIGHTOPT",
        "NORMALOPT", "LOOSEOPT".

        Returns
        -------
        str
            The string encoding the optimization level to be used in the output.
        """
        return self.__optimization_level

    @optimization_level.setter
    def optimization_level(self, value: str) -> None:
        if value is not None:
            ACCEPTED_VALUES = [
                "VERYTIGHTOPT",
                "TIGHTOPT",
                "NORMALOPT",
                "LOOSEOPT",
            ]
            if value.upper() not in ACCEPTED_VALUES:
                raise ValueError(
                    f"`{value}` is not a valid optimization level. Must be one of {', '.join(ACCEPTED_VALUES)}"
                )

            self.__optimization_level = value.upper()

        else:
            self.__optimization_level = None

    @property
    def scf_convergence_level(self) -> Optional[str]:
        """
        The scf convergence level to be used during the calculation. The possible values are "NORMALSCF", "LOOSESCF",
        "SLOPPYSCF", "STRONGSCF", "TIGHTSCF", "VERYTIGHTSCF", "EXTREMESCF".

        Returns
        -------
        str
            The string encoding the scf convergence level to be used during the calculation.
        """
        return self.__scf_convergence_level

    @scf_convergence_level.setter
    def scf_convergence_level(self, value: str) -> None:
        if value is not None:
            ACCEPTED_VALUES = [
                "NORMALSCF",
                "LOOSESCF",
                "SLOPPYSCF",
                "STRONGSCF",
                "TIGHTSCF",
                "VERYTIGHTSCF",
                "EXTREMESCF",
            ]
            if value.upper() not in ACCEPTED_VALUES:
                raise ValueError(
                    f"`{value}` is not a valid SCF convergence level. Must be one of {', '.join(ACCEPTED_VALUES)}"
                )

            self.__scf_convergence_level = value.upper()

        else:
            self.__scf_convergence_level = None

    @property
    def scf_convergence_strategy(self) -> Optional[str]:
        """
        The scf convergence strategy to be used during the calculation. The possible values are "EASYCONV", "NORMALCONV",
        "SLOWCONV", "VERYSLOWCONV", "FORCECONV", "IGNORECONV".

        Returns
        -------
        str
            The string encoding the scf convergence strategy to be used during the calculation.
        """
        return self.__scf_convergence_strategy

    @scf_convergence_strategy.setter
    def scf_convergence_strategy(self, value: str) -> None:
        if value is not None:
            ACCEPTED_VALUES = [
                "EASYCONV",
                "NORMALCONV",
                "SLOWCONV",
                "VERYSLOWCONV",
                "FORCECONV",
                "IGNORECONV",
            ]
            if value.upper() not in ACCEPTED_VALUES:
                raise ValueError(
                    f"`{value}` is not a valid convergence strategy. Must be one of {', '.join(ACCEPTED_VALUES)}"
                )

            self.__scf_convergence_strategy = value.upper()

        else:
            self.__scf_convergence_strategy = None
    
    @property
    def neb_mode(self) -> str:
        return self.__neb_mode
    
    @neb_mode.setter
    def neb_mode(self, mode: str) -> None:
        # Convert to upper and check if the user input corresponds to a valid option
        mode = mode.upper()
        if mode not in ['', 'CI', 'TS', 'ZOOM-CI', 'ZOOM-TS', 'IDPP']:
            logger.error("NEB mode must be either '', 'CI', 'TS', 'ZOOM-CI', 'ZOOM-TS', 'IDPP'")
            raise RuntimeError("NEB mode must be either '', 'CI', 'TS', 'ZOOM-CI', 'ZOOM-TS', 'IDPP'")
        
        # Set a validated NEB mode
        self.__neb_mode = mode

    @property
    def irc_direction(self) -> str:
        return self.__irc_direction

    @irc_direction.setter
    def irc_direction(self, direction: str) -> None:
        # Convert to lower and check if the user input corresponds to a valid option
        direction = direction.lower()
        if direction not in ['both', 'forward', 'backward', 'down']:
            logger.error("IRC direction must be either: 'both', 'forward', 'backward', 'down'")
            raise RuntimeError("IRC direction must be either: 'both', 'forward', 'backward', 'down'")

        # Set a validated IRC direction
        self.__irc_direction = direction
    
    @property
    def irc_init_hess(self) -> str:
        return self.__irc_init_hess

    @irc_init_hess.setter
    def irc_init_hess(self, init_hess: str) -> None:

        # Convert to lower and check if the user input corresponds to a valid option
        init_hess = init_hess.lower()
        if init_hess not in ['calc_anfreq', 'calc_numfreq', 'read']:
            logger.error("IRC Hessian initialization mode must be either: 'calc_anfreq', 'calc_numfreq', 'read'")
            raise RuntimeError("IRC Hessian initialization mode must be either: 'calc_anfreq', 'calc_numfreq', 'read'")
        
        # Set a validated IRC Hessian initialization mode
        self.__irc_init_hess = init_hess

    @property
    def irc_method(self) -> Optional[str]:
        return self.__irc_method

    @irc_method.setter
    def irc_method(self, method: Optional[str]) -> None:

        # If method is None (use default orca settings) just copy and exit
        if method is None:
            self.__irc_method = None

        # If the user provided explicit method check if the input corresponds to a valid option
        else:
            method = method.lower()
            if method not in ['morokuma', 'lqa']:
                logger.error("IRC Method must be either: 'morokuma', 'lqa'")
                raise RuntimeError("IRC Method must be either: 'morokuma', 'lqa'")
        
            self.__irc_method = method



class OrcaInput(Engine):
    """Interface for running Orca calculations.

    Parameters
    ----------
    method : str
        level of theory, by default "PBE"
    basis_set : str, optional
        basis set, by default "def2-TZVP"
    aux_basis : str, optional
        auxiliary basis set for RIJCOSX, by default "def2/J"
    solvent : str, optional
        SMD solvent, by default None
    optionals : str, optional
        optional keywords, by default ""
    blocks: Optional[Dict[str, Dict[str, Any]]]
        The dictionary of dictionaries encoding a series of custom blocks defined by the user
    ORCAPATH: str, optional
        the path or environment variable containing the path to the ORCA executable. If set
        to None (default) the orca executable will be loaded automatically.

    Examples
    --------
    An instance of an ``OrcaInput`` engine can be created by simply invoking the class constructor. As an example the
    following command can be invoked to define an engine capable of running electronic structure calculations at the
    ``M06-2X/def2-TZVP`` level of theory.

    >>> orca = OrcaInput(method="M062X", basis_set="def2-TZVP", aux_basis=None)
    """

    def __init__(
        self,
        method: str = "PBE",
        basis_set: str = "def2-TZVP",
        aux_basis: str = "def2/J",
        solvent: str = None,
        optionals: str = "",
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
        ORCAPATH: str = None,
    ) -> None:
        super().__init__(method)

        self.basis_set = basis_set if basis_set else ""
        self.aux_basis = aux_basis if aux_basis else ""
        self.solvent = solvent
        self.optionals = optionals
        self.blocks = blocks if blocks else {}
        self.__ORCAPATH = locate_orca(ORCAPATH if ORCAPATH else "orca")

        self.level_of_theory += f""" | basis: {basis_set} | solvent: {solvent}"""

        self.__output_suffix = f"orca_{method}"
        self.__output_suffix += f"_{basis_set}" if basis_set else ""
        self.__output_suffix += f"_{solvent}" if solvent else "_vacuum"
        self.__output_suffix = clean_suffix(self.__output_suffix)

    def write_input(
        self,
        mol: System,
        job_info: OrcaJobInfo,
    ) -> None:
        """
        Function responsible of writing the orca input file.

        Arguments
        ---------
        mol: System
            The molecule subject to the calculation.
        job_info: OrcaJobInfo
            The helper class encoding the calculation type.
        """
        mol.geometry.write_xyz(f"{mol.name}.xyz")

        logger.debug(f"Running ORCA calculation on {job_info.ncores} cores and {job_info.maxcore} MB of RAM")

        input = "%pal\n" f"  nprocs {job_info.ncores}\n" "end\n\n" f"%maxcore {job_info.maxcore}\n\n"

        if job_info.cosmors_block == {}:
            input += f"! {self.method} {self.basis_set} {self.optionals}\n"

            if self.aux_basis:
                input += f"! RIJCOSX {self.aux_basis}\n\n"

        if job_info.scf_convergence_strategy is not None or job_info.scf_convergence_level is not None:
            input += "! "

            if job_info.scf_convergence_level is not None:
                input += job_info.scf_convergence_level
                input += " "

            if job_info.scf_convergence_strategy is not None:
                input += job_info.scf_convergence_strategy
                input += " "
            input += "\n"

        if job_info.print_level is not None:
            input += f"! {job_info.print_level}\n\n"

        if job_info.opt is True:
            input += "! Opt\n" if job_info.optimization_level is None else f"! {job_info.optimization_level}\n"

        if job_info.scan is not None:
            input += "! Opt\n"

        if job_info.opt_ts is True:
            input += "! OptTS\n"

        if job_info.scan_ts is not None:
            input += "! ScanTS\n"

        if job_info.freq is True:
            if job_info.freq_numeric:
                input += "! NumFreq\n"
            else:
                input += "! Freq\n"

        if job_info.nearir is True:
            input += "! NearIR\n"

        if job_info.irc is True:
            input += "! IRC\n"

        if job_info.neb:
            if job_info.neb_mode == 'CI':
                input += "! NEB-CI\n"
            elif job_info.neb_mode == 'TS':
                input += "! NEB-TS\n"
            elif job_info.neb_mode == 'ZOOM-CI':
                input += "! ZOOM-NEB-CI\n"
            elif job_info.neb_mode == 'ZOOM-TS':
                input += "! ZOOM-NEB-TS\n"
            elif job_info.neb_mode == 'IDPP':
                input += "! NEB-IDPP\n"
            else:
                input += "! NEB\n"

        input += "\n"

        if job_info.parsed_blocks != {}:

            for name, block in job_info.parsed_blocks.items():

                input += f"%{name}\n"

                for key, entry in block.items():
                    if type(entry) is dict:
                        input += f"  {key}\n"
                        for subkey, subvalue in entry.items():
                            input += f"    {subkey} {subvalue}\n"
                        input += "  end\n"
                    else:
                        input += f"  {key} {entry}\n"

                input += "end\n\n"

        input += f"* xyzfile {mol.charge} {mol.spin} {mol.name}.xyz\n\n"

        with open("input.inp", "w") as inp:
            inp.writelines(input)

        return

    def spe(
        self,
        mol: System,
        ncores: int = None,
        maxcore: int = 750,
        save_cubes: bool = False,
        cube_dim: int = 250,
        hirshfeld: bool = False,
        inplace: bool = False,
        remove_tdir: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        """
        Single point energy calculation.

        Parameters
        ----------
        mol : System object
            input molecule to use in the calculation
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        save_cubes: bool, optional
            if set to True, will save a cube file containing electronic and spin densities,
            by default False.
        cube_dim: int, optional
            resolution for the cube files (default 250)
        hirshfeld: bool
            if set to true, will run the Hirshfeld population analysis. (default: False)
        inplace : bool, optional
            updates info for the input molecule instead of outputting a new molecule object,
            by default False
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        newmol : System object
            Output molecule containing the new energies.

        Examples
        --------
        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, a single point calculation on a molecule
        ``mol`` can be run using the command:

        >>> newmol = orca.spe(mol)

        The ``newmol`` object will contain the same geometry of the molecule ``mol`` and the ``electronic_energy``
        property will be set according to the energy provided by the level of theory encoded into the ``orca`` engine.
        If a new instance of the molecule ``mol`` is not wanted. The properties of the molecule can be set using the flag
        ``inplace``.

        >>> orca.spe(mol, inplace=True)

        In doing so, the molecule ``mol`` will be updated with the computed energy without returning anything.
        """
        logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} SPE")

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_spe",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.cube_dim = None if save_cubes is False else cube_dim
            job_info.hirshfeld = hirshfeld
            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            if inplace is False:
                newmol = System.from_xyz(f"{mol.name}.xyz", charge=mol.charge, spin=mol.spin)
                newmol.properties = copy.copy(mol.properties)
                self.parse_output(newmol)

            else:
                self.parse_output(mol)

            process_output(mol, self.__output_suffix, "spe", mol.charge, mol.spin, save_cubes=save_cubes)

            if remove_tdir:
                shutil.rmtree(tdir)

            if inplace is False:
                return newmol

    def opt(
        self,
        mol: System,
        ncores: int = None,
        maxcore: int = 750,
        save_cubes: bool = False,
        cube_dim: int = 250,
        hirshfeld: bool = False,
        inplace: bool = False,
        remove_tdir: bool = True,
        optimization_level: Optional[str] = None,
        frequency_analysis: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        """
        Geometry optimization + frequency analysis.

        Parameters
        ----------
        mol : System object
            input molecule to use in the calculation
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        save_cubes: bool, optional
            if set to True, will save a cube file containing electronic and spin densities,
            by default False.
        cube_dim: int, optional
            resolution for the cube files (default 250)
        hirshfeld: bool
            if set to true, will run the Hirshfeld population analysis. (default: False)
        inplace : bool, optional
            updates info for the input molecule instead of outputting a new molecule object,
            by default False
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        optimization_level: str
            The convergence level to be adopted during the geometry optimization (Default: NORMALOPT)
        frequency_analysis: bool
            If set to True (default) will also compute the vibration modes of the molecule and the frequencies. If the
            optimization is run in solvent, it will automatically switch to numerical frequencies.
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        newmol : System object
            Output molecule containing the new geometry and energies.

        Examples
        --------
        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, a geometry optimization of the molecule
        ``mol`` can be performed using the command:

        >>> newmol = orca.opt(mol)

        The ``newmol`` object will contain the optimized geometry of the molecule ``mol`` and the ``electronic_energy``
        property will be set according to the energy provided by the level of theory encoded into the ``orca`` engine.
        By default a frequency analysis will also be performed at the end of the optimization process. As such, vibrational
        frequencies and normal modes will also be set among the properties of ``newmol``. If the frequency analysis is not
        required,it can be avoided setting the proper ``frequency_analysis`` flag according to:

        >>> newmol = orca.opt(mol, frequency_analysis=False)

        If a new instance of the molecule ``mol`` is not wanted. The properties and geometry of the molecule can be
        updated inplace using the command:

        >>> orca.opt(mol, inplace=True)
        """

        logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} OPT")

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_opt",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.opt = True
            job_info.freq = frequency_analysis
            job_info.cube_dim = None if save_cubes is False else cube_dim
            job_info.hirshfeld = hirshfeld
            job_info.optimization_level = optimization_level
            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            if inplace is False:
                newmol = System.from_xyz("input.xyz", charge=mol.charge, spin=mol.spin)
                newmol.name = mol.name
                newmol.geometry.level_of_theory_geometry = self.level_of_theory
                self.parse_output(newmol)

            else:
                mol.geometry.load_xyz("input.xyz")
                mol.geometry.level_of_theory_geometry = self.level_of_theory
                self.parse_output(mol)

            process_output(mol, self.__output_suffix, "opt", mol.charge, mol.spin, save_cubes=save_cubes)

            if remove_tdir:
                shutil.rmtree(tdir)

            if inplace is False:
                return newmol

    def opt_ts(
        self,
        mol: System,
        ncores: int = None,
        maxcore: int = 750,
        save_cubes: bool = False,
        cube_dim: int = 250,
        hirshfeld: bool = False,
        inplace: bool = False,
        remove_tdir: bool = True,
        scf_convergence_level: Optional[str] = "TIGHTSCF",
        convergence_strategy: Optional[str] = "SLOWCONV",
        calculate_hessian: bool = True,
        frequency_analysis: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        """
        Transition state optimization + frequency analysis.

        Parameters
        ----------
        mol : System object
            input molecule to use in the calculation
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        save_cubes: bool, optional
            if set to True, will save a cube file containing electronic and spin densities,
            by default False.
        cube_dim: int, optional
            resolution for the cube files (default 250)
        hirshfeld: bool
            if set to true, will run the Hirshfeld population analysis. (default: False)
        inplace : bool, optional
            updates info for the input molecule instead of outputting a new molecule object,
            by default False
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        scf_convergence_level: Optional[str]
            The SCF level of convergence to be adopted during the transition state optimization (Default: TIGHTSCF)
        convergence_strategy: Optional[str]
            The SCF convergence strategy to be adopted during the transition state optimization (Default: SLOWCONV)
        calculate_hessian: bool
            If set to True (default) will compute the exact Hessian before the first optimization step.
        frequency_analysis: bool
            If set to True (default) will also compute the vibration modes of the molecule and the frequencies. If the
            optimization is run in solvent, it will automatically switch to numerical frequencies.
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        newmol : System object
            Output molecule containing the new geometry and energies.

        Examples
        --------
        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, a transition state optimization can be
        performed, starting from a good transition state guess ``guess``, using the command:

        >>> transition_state = orca.opt_ts(guess)

        The ``transition_state`` object will contain the optimized geometry of the transition state and the corresponding
        ``electronic_energy`` property will be set according to the energy provided by the level of theory encoded into the
        ``orca`` engine. By default a frequency analysis will also be performed at the end of the optimization process.
        As such, vibrational frequencies and normal modes will also be set among the properties of ``transition_state``.
        Keep in mind that the function computes a structure located on a first-order saddle point and, as such, an
        imaginary mode should be expected. If the frequency analysis is not required, it can be avoided setting the proper
        ``frequency_analysis`` flag according to:

        >>> transition_state = orca.opt(guess, frequency_analysis=False)

        If a new instance of the molecule ``guess`` is not wanted. The properties and geometry of the transition state can be
        updated inplace using the command:

        >>> orca.opt(guess, inplace=True)

        The original ``guess`` will be updated with the newly defined transition state structure.
        """

        logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} OPT TS")

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_optTS",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.opt_ts = True
            job_info.freq = frequency_analysis
            job_info.cube_dim = None if save_cubes is False else cube_dim
            job_info.calc_hess = calculate_hessian
            job_info.hirshfeld = hirshfeld
            job_info.scf_convergence_level = scf_convergence_level
            job_info.scf_convergence_strategy = convergence_strategy
            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            if inplace is False:
                newmol = System.from_xyz("input.xyz", charge=mol.charge, spin=mol.spin)
                newmol.name = mol.name
                newmol.geometry.level_of_theory_geometry = self.level_of_theory
                self.parse_output(newmol)

            else:
                mol.geometry.load_xyz("input.xyz")
                mol.geometry.level_of_theory_geometry = self.level_of_theory
                self.parse_output(mol)

            process_output(mol, self.__output_suffix, "optTS", mol.charge, mol.spin, save_cubes=save_cubes)

            if remove_tdir:
                shutil.rmtree(tdir)

            if inplace is False:
                return newmol

    def freq(
        self,
        mol: System,
        numerical: bool = False,
        ncores: int = None,
        maxcore: int = 750,
        inplace: bool = False,
        remove_tdir: bool = True,
        raman: bool = False,
        overtones: bool = False,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        """
        Frequency analysis (analytical frequencies).

        Note: if the SMD solvation model is detected, defaults to numerical frequencies
        (analytical frequencies are not currently supported)

        Parameters
        ----------
        mol : System object
            input molecule to use in the calculation
        numerical : bool, optional
            If set to True will compute the vibrationa analysis using numerical
            (one or two-sided) differentiation of analytical gradients (default: False)
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        inplace : bool, optional
            updates info for the input molecule instead of outputting a new molecule object,
            by default False
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        raman: bool
            If set to True will compute the Raman spectrum. (default: False)
        overtones: bool
            If set to True will enable the computation of infrared overtones and combination
            bands. (default: False)
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        newmol : System object
            Output molecule containing the new energies.

        Examples
        --------
        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, an analytical frequency analysis of
        the molecule ``mol`` can be run using the command:

        >>> newmol = orca.freq(mol)

        **Warning:** Analytical frequencies are not supported during in-solvent calculations.

        The ``newmol`` object will contain the same geometry of the molecule ``mol`` together with all the vibrational data
        computed during the frequency analysis process. If a new instance of the molecule ``mol`` is not wanted. The
        properties of the molecule can be set using the flag ``inplace``.

        >>> orca.freq(mol, inplace=True)

        In doing so, the molecule ``mol`` will be updated with the computed properties without returning anything.
        """
        ftype = "freq" if numerical is False else "nfreq"
        logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} {ftype.upper()}")

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_{ftype}",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.freq = True
            job_info.freq_numeric = numerical
            job_info.raman = raman
            job_info.nearir = overtones
            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            if inplace is False:
                newmol = System.from_xyz(f"{mol.name}.xyz", charge=mol.charge, spin=mol.spin)
                newmol.properties = copy.copy(mol.properties)
                self.parse_output(newmol)

            else:
                self.parse_output(mol)

            process_output(mol, self.__output_suffix, ftype, mol.charge, mol.spin)

            if remove_tdir:
                shutil.rmtree(tdir)

            if inplace is False:
                return newmol

    def scan(
        self,
        mol: System,
        scan: str = None,
        constraints: str = None,
        invertconstraints: bool = False,
        ncores: int = None,
        maxcore: int = 750,
        remove_tdir: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> ReactionPath:
        """
        Relaxed surface scan.

        Parameters
        ----------
        mol : System object
            input molecule to use in the calculation
        scan : str
            string for the scan section in the %geom block
        constraints : str
            string for the constraints section in the %geom block
        invertconstraints : bool, optional
            if True, treats the constraints block as the only coordinate NOT to constrain
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        scan_list : ReactionPath
            Output ReactionPath containing the scan frames.

        Examples
        --------
        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, a relaxed surface scan of one or more
        coordinates of the molecule ``mol`` can be run passing a properly formatted scan instruction to the `scan` method.
        As an example, the scan string ``"B 0 1 = 1.0, 3.0, 10"`` will scan the bond between the first two atoms in the
        molecule ``mol`` dividing the range from 1Å to 3Å in 10 equal steps (extremes are included). The syntax of the
        command is:

        >>> output = orca.scan(mol, scan="B 0 1 = 1.0, 3.0, 10")

        The ``output`` object is of type ``ReactionPath`` and will contain all the evaluated structures together with their
        electronic energies.
        """

        logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} SCAN")

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_scan",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.scan = scan
            job_info.constraints = constraints
            job_info.invert_constraints = invertconstraints
            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            xyz_list = [
                xyz
                for xyz in os.listdir(".")
                if os.path.splitext(xyz)[1] == ".xyz"
                and os.path.splitext(xyz)[0][:5] == "input"
                and xyz != "input.xyz"
                and xyz != "input_trj.xyz"
            ]

            #Ensure that the xyz file list is ordered according to numbering
            xyz_list.sort(key=lambda xyz: int(os.path.splitext(xyz)[0].split(".")[-1]))

            mol_list = []

            # ---> evaluate if this section should/could be included in parse_output
            energies = []
            with open("output.out", "r") as f:
                read_energies = False
                for line in f:
                    if "The Calculated Surface using the SCF energy" in line:
                        read_energies = True
                        continue
                    if read_energies:
                        if len(line.split()) == 2:
                            energies.append(float(line.split()[-1]))
                        else:
                            break
            # <---

            for xyz in xyz_list:
                index = xyz.split(".")[1]
                shutil.move(f"input.{index}.xyz", f"{mol.name}.{index}.xyz")
                system = System.from_xyz(f"{mol.name}.{index}.xyz", charge=mol.charge, spin=mol.spin)
                system.properties.set_electronic_energy(energies.pop(0), self)
                mol_list.append(system)

            reaction_path = ReactionPath(mol_list, name = f"Scan_{mol.name}")

            process_output(mol, self.__output_suffix, "scan", mol.charge, mol.spin)
            if remove_tdir:
                shutil.rmtree(tdir)

            return reaction_path

    def scan_ts(
        self,
        mol: System,
        scan: str = None,
        fullscan: bool = False,
        constraints: str = None,
        invertconstraints: bool = False,
        frequency_analysis: bool = True,
        scf_convergence_level: Optional[str] = "TIGHTSCF",
        convergence_strategy: Optional[str] = "SLOWCONV",
        ncores: int = None,
        maxcore: int = 750,
        inplace: bool = False,
        remove_tdir: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[System, ReactionPath]:
        """
        Relaxed surface scan based transition state search.

        Parameters
        ----------
        mol : System object
            input molecule to use in the calculation
        scan : str
            string for the scan section in the %geom block
        fullscan: bool
            If set to True will not stop the scan when the transition state has been located (default: False)
        constraints : str
            string for the constraints section in the %geom block
        invertconstraints : bool, optional
            if True, treats the constraints block as the only coordinate NOT to constrain
        frequency_analysis: bool
            If set to True (default) will also compute the vibration modes of the molecule and the frequencies. If the
            optimization is run in solvent, it will automatically switch to numerical frequencies.
        scf_convergence_level: Optional[str]
            The SCF level of convergence to be adopted during the transition state optimization (Default: TIGHTSCF)
        convergence_strategy: Optional[str]
            The SCF convergence strategy to be adopted during the transition state optimization (Default: SLOWCONV)
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        inplace : bool
            If set to True will update the given `mol` System with the optimized transition state structure. If set to
            False (default) will return a new system object with the optimized transition state structure together with
            a ReactionPath object encoding the explored scan steps.
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        System
            The optimized transition state structure. (only if inplace is False)
        Reaction Path
            Output Reaction Path containing the scan frames. (only if inplace is False)

        Examples
        --------
        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, a transition state search based on a
        relaxed surface scan of one coordinate of the molecule ``mol`` can be run passing a properly formatted scan
        instruction to the ``scan_ts`` method. The scan will be performed until a maximum in the energy profile is found.
        The structure located at the local maximum will then be used as a guess in a transition state optimization procedure.
        As an example, the scan string ``"B 0 1 = 1.0, 3.0, 10"`` will scan the bond between the first two atoms in the
        molecule ``mol`` dividing the range from 1Å to 3Å in 10 equal steps (extremes are included). The syntax of the
        command is:

        >>> transition_state, scan_reaction_path = orca.scan_ts(mol, scan="B 0 1 = 1.0, 3.0, 10")

        The ``transition_state`` object is of type ``System`` and encodes the optimized transition state structure while the
        ``scan_reaction_path`` object is of type ``ReactionPath`` and will contain all the evaluated structures during the scan step.
        """

        logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} SCAN TS")

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_scanTS",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.scan_ts = scan
            job_info.freq = frequency_analysis
            job_info.fullscan = fullscan
            job_info.constraints = constraints
            job_info.invert_constraints = invertconstraints
            job_info.scf_convergence_level = scf_convergence_level
            job_info.scf_convergence_strategy = convergence_strategy
            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            if inplace is True:
                mol.geometry.load_xyz("input.xyz")
                mol.geometry.level_of_theory_geometry = self.level_of_theory
                self.parse_output(mol)

                process_output(mol, self.__output_suffix, "scanTS", mol.charge, mol.spin)
                if remove_tdir:
                    shutil.rmtree(tdir)

            else:
                xyz_list = [
                    xyz
                    for xyz in os.listdir(".")
                    if xyz.endswith(".xyz")
                    and os.path.splitext(xyz)[0][:5] == "input"
                    and xyz != "input.xyz"
                    and xyz != "input_trj.xyz"
                ]

                energies = []
                with open("output.out", "r") as f:
                    read_energies = False
                    for line in f:
                        if "The Calculated Surface using the SCF energy" in line:
                            read_energies = True
                            continue
                        if read_energies:
                            if len(line.split()) == 2:
                                energies.append(float(line.split()[-1]))
                            else:
                                break

                indexed_mol_list = []
                for xyz in xyz_list:
                    if xyz.endswith(".refined.xyz"):
                        continue

                    index = xyz.split(".")[1]
                    shutil.copy(f"input.{index}.xyz", f"{mol.name}.{index}.xyz")
                    system = System.from_xyz(f"{mol.name}.{index}.xyz", charge=mol.charge, spin=mol.spin)
                    system.properties.set_electronic_energy(energies[int(index) - 1], self)
                    indexed_mol_list.append([int(index), system])

                indexed_mol_list.sort(key=lambda v: v[0])
                reaction_path = ReactionPath([x[1] for x in indexed_mol_list], name = f"Scan-TS_{mol.name}")

                shutil.move("input.xyz", f"{mol.name}_TS.xyz")
                newmol = System.from_xyz(f"{mol.name}_TS.xyz", charge=mol.charge, spin=mol.spin)
                self.parse_output(newmol)

                process_output(mol, self.__output_suffix, "scanTS", mol.charge, mol.spin)
                if remove_tdir:
                    shutil.rmtree(tdir)

                return newmol, reaction_path

    def irc(
        self,
        transition_state: System,
        maxiter: int = 20,
        method: Optional[str] = None,
        direction: str = 'both',
        hess_mode: int = 0,
        init_hess: str = 'calc_anfreq',
        hess_filename: str = None,
        ncores: int = None,
        maxcore: int = 750,
        remove_tdir: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> ReactionPath:
        """
        Run an Intrinsic Reaction Coordinate (IRC) calculation starting from an optimized
        transition state structure, and return the reaction path corresponding to the
        minimum energy path connecting the reactant and product geometries.

        The IRC is computed by following the potential energy surface downhill from the
        transition state in one or both directions along the reaction coordinate.

        Arguments
        ---------
        transition_state : System
            The optimized transition state structure to be used as the starting point
            for the IRC calculation.
        maxiter : int, optional
            Maximum number of optimization steps to perform in each direction of the IRC (default: 20).
        method : Optional[str]
            The method used to integrate coordinates following the gradients from the TS:
                - ``'morokuma'`` – use steepest-descent (SD)
                -``'lqa'`` – incorporate Hessian information using Local Quadratic Approximation (LQA)
            If `None`, the `Method` keyword is omitted and ORCA's default integration method is used (`morokuma`
            for `orca <= 6.1.0`, `lqa` for `orca >= 7.0.0`).
        direction : str, optional
            Direction of the IRC calculation. Possible values are:
                - ``'both'`` – run the IRC in both forward and backward directions (default).
                - ``'forward'`` – follow the path toward the product/reactant only.
                - ``'backward'`` – follow the path toward the reactant/product only.
                - ``'down'`` – follow the reaction coordinate downhill in the gradient direction.
        hess_mode : int, optional
            Number of the eigenvector of the eigenmode with the lowest frequency to be followed 
            for the initial displacement. Default is 0 (the mode with the lowest frequency, 
            typically the imaginary mode at the transition state).
        init_hess : str, optional
            Method used for initializing the Hessian. Possible values are:
                - ``'calc_anfreq'`` – compute the analytic Hessian (default).
                - ``'calc_numfreq'`` – compute the numerical Hessian.
                - ``'read'`` – read the Hessian from a file (must be used with ``hess_filename``).
        hess_filename : str, optional
            Path to the input Hessian file to be used when ``init_hess='read'``.
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overwrite the block option eventually set on the `OrcaInput` class construction.

        Raises
        ------
        RuntimeError
            Raised if the given `System` object is not suitable for an IRC calculation
            (e.g. invalid or missing transition state data).

        Returns
        -------
        ReactionPath
            The reaction path object containing the sequence of optimized structures
            along the computed intrinsic reaction coordinate.

        Examples
        --------
        :BASIC IRC CALCULATION:

        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class and
        a valid transition state ``ts`` structure, an IRC calculation can be run with:

        >>> reaction_path = orca.irc(ts)

        The returned ``reaction_path`` object is of type ``ReactionPath`` and contains
        the sequence of geometries along the intrinsic reaction coordinate.

        :CUSTOM IRC SETTINGS:

        To perform an IRC only in the forward direction with a precomputed Hessian:

        >>> reaction_path = orca.irc(
        ...     ts,
        ...     direction='forward',
        ...     init_hess='read',
        ...     hess_filename='ts_freq.hess',
        ... )

        **Note:**  
        The transition state structure must be a valid stationary point with exactly
        one imaginary frequency, and its charge, spin multiplicity, and atom ordering
        must be consistent with the expected reaction path.
        """
        direction = direction.lower()
        logger.info(f"Running a IRC calculation - {self.method}")
        logger.info(f"Transition State: {transition_state.name}, charge {transition_state.charge} spin {transition_state.spin}")

        if init_hess.lower() == 'read':
            if hess_filename is None:
                logger.error("A Hessian filename must be provided when init_hess='read'.")
                raise ValueError("A Hessian filename must be provided when init_hess='read'.")

            if not isfile(hess_filename):
                logger.error(f"The Hessian initialization file provided for IRC ({hess_filename}) cannot be found")
                raise FileNotFoundError(f"The Hessian initialization file provided for IRC ({hess_filename}) cannot be found")

            hess_file_path = abspath(hess_filename)
            hess_filename = basename(hess_file_path)

        elif hess_filename is not None:
            logger.error(f"hess_filename can only be provided when init_hess='read'.")
            raise ValueError("hess_filename can only be provided when init_hess='read'.")

        tdir = mkdtemp(
            prefix=transition_state.name + "_",
            suffix=f"_{self.__output_suffix}_IRC",
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):

            transition_state.geometry.write_xyz(f"{transition_state.name}.xyz")

            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if transition_state.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.irc = True
            job_info.irc_maxiter = maxiter
            job_info.irc_direction = direction
            job_info.irc_method = method
            job_info.irc_hess_mode = hess_mode
            job_info.irc_init_hess = init_hess
            job_info.irc_hess_filename = hess_filename

            job_info.user_blocks = blocks if blocks else self.blocks

            if hess_filename is not None:
                shutil.copy2(hess_file_path, join(tdir, hess_filename))

            self.write_input(mol=transition_state, job_info=job_info)

            # Check if the available version of orca is >= 7.0.0 and verify selected method
            if not locate_orca(f"{self.__ORCAPATH}", ">=7.0.0"):
    
                if job_info.irc_method == "lqa":
                    msg = f"LQA method for IRC integration is supported only by versions of ORCA >= 7.0.0."
                    logger.error(msg)
                    raise RuntimeError(msg)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            path_name = "IRC_"

            if direction == 'both':
                MEP_systems = split_multixyz(transition_state, "input_IRC_Full_trj.xyz", suffix="IRC_Full", engine=self)
                path_name += "full"

            elif direction == 'forward':
                MEP_systems = split_multixyz(transition_state, "input_IRC_F_trj.xyz", suffix="IRC_Fwd", engine=self)
                path_name += "forward"

            elif direction == 'backward':
                MEP_systems = split_multixyz(transition_state, "input_IRC_B_trj.xyz", suffix="IRC_Bwd", engine=self)
                path_name += "backward"
            
            elif direction == 'down':
                MEP_systems = split_multixyz(transition_state, "input_IRC_D_trj.xyz", suffix="IRC_Down", engine=self)
                path_name += "down"
            
            path_name += f"_{transition_state.name}"
            MEP_reaction_path = ReactionPath(MEP_systems, name=path_name)

            if remove_tdir:
                shutil.rmtree(tdir)

            return MEP_reaction_path

    def neb(
        self,
        mode: str,
        reactant: System,
        product: System,
        guess: Optional[System] = None,
        nimages: Optional[int] = None,
        preoptimize: bool = False,
        ncores: int = None,
        maxcore: int = 750,
        remove_tdir: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Union[ReactionPath, Tuple[System, ReactionPath]]:
        """
        Run a nudged elastic band calculation (NEB) and output the reaction path encoding the optimized
        minimum energy path trajectory. If the TS mode is requested (NEB-TS), the NEB is followed by a 
        transition state optimization and this function will output the optimized transition state structure 
        together with the reaction path encoding the optimized minimum energy path trajectory.

        Arguments
        ---------
        mode : str
            The NEB mode to be used in the calculation. Possible values are:  
                - ``''`` - standard NEB calculation (NEB).
                - ``'CI'`` - climbing image NEB (NEB-CI).
                - ``'TS'`` - NEB calculation followed by a transition state optimization (NEB-TS).
                - ``'ZOOM-CI'`` - Climbing Image NEB plus zoomed climbing image NEB calculation (ZOOM-NEB-CI).
                - ``'ZOOM-TS'`` - NEB calculation plus zoomed NEB calculation plus subsequent TS optimization (ZOOM-NEB-TS).
                - ``'IDPP'`` - IDPP (Initial Path) NEB calculation - for estimation of path length (NEB-IDPP).

        reactant: System
            The starting structure to be used in the calculation
        product: System
            The final structure to be used in the calculation
        guess: Optional[System]
            The guess for the transition state structure.
        nimages: int
            The number of images (without the fixed endpoints) to be used in the calcluation (default: 8)
        preoptimize: bool
            If set to True, will run a preoptimization in internal coordinates of the reactant and product structures.
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overwrite the block option eventually set on the `OrcaInput` class construction

        Raises
        ------
        RuntimeError
            Exception raised if the given `System` objects are not compatible with a NEB-CI calculation (e.g. same name
            or different charge or spin multiplicity)

        Returns
        -------
        System, ReactionPath
            If `mode` is `'TS'`, returns a tuple:
            - `System`: The optimized transition state structure obtained from the NEB-TS.
            - `ReactionPath`: The reaction path object containing the structures along the minimum energy path.

        ReactionPath
            If `mode` is not `'TS'`, returns only the reaction path object.

        Examples
        --------
        :NORMAL NEB CALCULATION:

        Starting from an initialized instance ``orca`` of the ``OrcaInput`` class, a climbing image nudged elastic band
        calculation, returning the minimum energy path (MEP) connecting a ``reactant`` and a ``product`` structures, can
        be run invoking the ``neb`` command according to the syntax:

        >>> reaction_path = orca.neb('', reactant, product)

        The ``reaction_path`` object is of type ``ReactionPath`` and will contain all the evaluated structures along the computed
        minimum energy path.

        :NEB-TS CALCULATION:

        >>> transition_state, mep_reaction_path = orca.neb('TS', reactant, product)

        The ``transition_state`` object is of type ``System`` and encodes the optimized transition state structure. The
        ``mep_reaction_path`` object is of type ``ReactionPath`` and will contain all the evaluated structures along the computed
        minimum energy path.

        For complex calculation a transition state ``guess`` can be provided to the routine by using the ``guess`` option:

        >>> transition_state, mep_reaction_path = orca.neb('TS', reactant, product, guess=guess)

        **Note:** All the structures (``reactant``, ``product``, ``guess``) should have the same charge, spin multiplicity but
        different names.
        """
        mode = mode.upper()
        logger.info(f"Running a NEB {mode} calculation - {self.method}")
        logger.info(f"Reactant: {reactant.name}, charge {reactant.charge} spin {reactant.spin}")
        logger.info(f"Product:  {product.name}, charge {product.charge} spin {product.spin}")

        if guess is not None:
            logger.info(f"TS guess:  {guess.name}, charge {guess.charge} spin {guess.spin}")

            if reactant.name == guess.name:
                logger.error("NEB required with reactant and TS guess with the same name")
                raise RuntimeError("Reactant and TS guess must have different names")

            if reactant.spin != guess.spin:
                logger.error("NEB required with reactant and TS guess having different spin multiplicities.")
                raise RuntimeError("Reactant and TS guess must have the same spin multiplicity")

            if reactant.charge != guess.charge:
                logger.error("NEB required with reactant and TS guess having different charge.")
                raise RuntimeError("Reactant and TS guess must have the same charge")

        if reactant.name == product.name:
            logger.error("NEB required with reactant and product with the same name")
            raise RuntimeError("Reactant and product must have different names")

        if reactant.spin != product.spin:
            logger.error("NEB required with reactant and product having different spin multiplicities.")
            raise RuntimeError("Reactant and product must have the same spin multiplicity")

        if reactant.charge != product.charge:
            logger.error("NEB required with reactant and product having different charge.")
            raise RuntimeError("Reactant and product must have the same charge")
        
        if mode not in ['', 'CI', 'TS', 'ZOOM-CI', 'ZOOM-TS', 'IDPP']:
            logger.error("NEB mode must be either '', 'CI', 'TS', 'ZOOM-CI', 'ZOOM-TS', 'IDPP'")
            raise RuntimeError("NEB mode must be either '', 'CI', 'TS', 'ZOOM-CI', 'ZOOM-TS', 'IDPP'")

        # Generate a specific folder suffix to distinguish between different type of NEB
        mode_name = "NEB" + "" if mode == '' else f"NEB-{mode}"
        folder_suffix = f"_{self.__output_suffix}_{mode_name}"

        tdir = mkdtemp(
            prefix=reactant.name + "_" + product.name + "_",
            suffix=folder_suffix,
            dir=os.getcwd(),
        )

        with sh.pushd(tdir):

            product.geometry.write_xyz(f"{product.name}.xyz")

            if guess is not None:
                guess.geometry.write_xyz(f"{guess.name}.xyz")

            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if reactant.spin == 1 else False
            job_info.solvent = self.solvent
            job_info.neb = True
            job_info.neb_mode = mode
            job_info.neb_product = f"{product.name}.xyz"
            job_info.neb_ts_guess = f"{guess.name}.xyz" if guess is not None else None
            job_info.neb_images = nimages
            job_info.neb_preopt = preoptimize

            job_info.user_blocks = blocks if blocks else self.blocks

            self.write_input(mol=reactant, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            if mode == 'IDPP':
                # In IDPP mode set engine to `None` to avoid parsing zeros as converged electronic energies
                MEP_systems = split_multixyz(reactant, "input_initial_path_trj.xyz", suffix="IDPP", engine=None)
            else:
                MEP_systems = split_multixyz(reactant, "input_MEP_trj.xyz", suffix="MEP", engine=self)
            
            path_name = mode_name + "_" + reactant.name + "_" + product.name
            MEP_reaction_path = ReactionPath(MEP_systems, name=path_name)

            if 'TS' in mode:
                transition_state = System.from_xyz("input.xyz", charge=reactant.charge, spin=reactant.spin)
                transition_state.name = f"{reactant.name}_TS"
                self.parse_output(transition_state)

                process_output(
                    transition_state, self.__output_suffix, "neb-ts", transition_state.charge, transition_state.spin
                )

            if remove_tdir:
                shutil.rmtree(tdir)

            if 'TS' in mode:
                return transition_state, MEP_reaction_path
            else:
                return MEP_reaction_path

    def cosmors(
        self,
        mol: System,
        solvent: Optional[str] = None,
        solventfile: Optional[str] = None,
        use_engine_settings: bool = False,
        ncores: int = None,
        maxcore: int = 750,
        remove_tdir: bool = True,
        blocks: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> float:
        """
        COSMO-RS calculation using OpenCOSMO-RS. (Requires orca 6.0.0 or above)

        Parameters
        ----------
        mol : System
            input molecule to use in the calculation
        solvent: Optional[str]
            The name of the solvent to be used in the calculation (if internal model is available).
        solventfile: Optional[str]
            The `.cosmorsxyz` file containing the structure of the solvent (only required if solvent is `None`)
        use_engine_settings: bool
            If set to `True`, will use the level of theory of the engine to run the calculation else the calculation will
            be executed using the default BP86/def2-TZVPD (the one used to parametrize the openCOSMO-RS model)
        ncores : int, optional
            number of cores, by default all available cores
        maxcore : int, optional
            memory per core, in MB, by default 750
        remove_tdir : bool, optional
            temporary work directory will be removed, by default True
        blocks : Optional[Dict[str, Dict[str, Any]]]
            The dictionary of dictionaries encoding a series of custom blocks defined by the user. If set to a non-empty
            value, will overvrite the block option eventually set on the `OrcaInput` class construction

        Returns
        -------
        solvation_free_energy : float
            The solvation free energy
        """
        if use_engine_settings:
            logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - {self.method} COSMO-RS")
            logger.warning(
                "OpenCOSMO-RS has been parametrized using BP86/def2-TZVPD, running calculations with other levels of theory is not advisable."
            )
        else:
            logger.info(f"{mol.name}, charge {mol.charge} spin {mol.spin} - BP86/def2-TZVPD COSMO-RS")

        # Check if the available version of orca is >= 6.0.0
        if not locate_orca(f"{self.__ORCAPATH}", ">=6.0.0"):
            msg = f"COSMO-RS is supported only by version of ORCA >= 6.0.0."
            logger.error(msg)
            raise RuntimeError(msg)

        tdir = mkdtemp(
            prefix=mol.name + "_",
            suffix=f"_{self.__output_suffix}_cosmors",
            dir=os.getcwd(),
        )

        # Obtain the blocks provided by the user in the function call or engine settings
        user_blocks = deepcopy(blocks if blocks else self.blocks)

        # If the user provided no block create an empty dictionary
        if user_blocks is None:
            user_blocks = {}

        # Add to the cosmors block the settings from method arguments
        cosmors_block = {}
        if user_blocks is not None and "cosmors" in user_blocks:
            cosmors_block = deepcopy(user_blocks["cosmors"])

        if solvent is not None:
            cosmors_block["solvent"] = f'"{solvent}"'

        elif solventfile is not None:
            if isfile(solventfile) is False:
                raise FileExistsError(f"Solvent file not found: {solventfile}")

            # Copy the solvent file to the teporary directory
            solventname = basename(solventfile).split(".")[0]
            shutil.copy(solventfile, join(tdir, f"{solventname}.cosmorsxyz"))
            cosmors_block["solventfilename"] = f'"{solventname}"'

        else:
            if self.solvent is not None:
                cosmors_block["solvent"] = f'"{self.solvent}"'
                msg = f"Solvent not explicitly indicated in COSMO-RS call. The calculation will be run using the engine solvent ({self.solvent})."
                logger.info(msg)
            else:
                raise ValueError("Cannot run COSMO-RS calculation with neither solvent name nor structure file.")

        if use_engine_settings:
            cosmors_block["dftfunc"] = f'"{self.method}"'
            cosmors_block["dftbas"] = f'"{self.basis_set}"'

        user_blocks["cosmors"] = cosmors_block

        with sh.pushd(tdir):
            job_info = OrcaJobInfo()
            job_info.ncores = ncores
            job_info.maxcore = maxcore
            job_info.is_singlet = True if mol.spin == 1 else False
            job_info.user_blocks = user_blocks

            self.write_input(mol=mol, job_info=job_info)

            cmd = f"{self.__ORCAPATH} input.inp > output.out '{cfg.MPI_FLAGS}'"
            logger.debug(f"Running Orca with command: {cmd}")
            os.system(cmd)

            solvation_free_energy = None
            with open("output.out", "r") as outfile:
                for line in outfile:
                    if "Free energy of solvation (dGsolv)" in line:
                        solvation_free_energy = float(line.split()[-4])

            output_suffix = f"orca"
            if use_engine_settings:
                output_suffix = f"_{self.method}_{self.basis_set}"
            else:
                output_suffix = "_BP86_def2-TZVPD"

            output_suffix = clean_suffix(output_suffix)

            process_output(mol, output_suffix, "cosmors", mol.charge, mol.spin)

            if remove_tdir:
                shutil.rmtree(tdir)

            return solvation_free_energy

    def parse_output(self, mol: System) -> None:
        """
        The function will parse an ORCA output file automatically looking for all the relevant
        numerical properties derived form a calculation. All the properties of the given molecule
        will be set or updated.

        Parameters
        ----------
        mol: System
            The System to which the properties must be written to.

        Raises
        ------
        RuntimeError
            Exception raised if the given path to the output file is not valid.
        """

        if not os.path.isfile("output.out"):
            raise RuntimeError("Cannot parse output, the `output.out` file does not exist.")

        normal_termination = False
        with open("output.out", "r") as outfile:
            for line in outfile:
                if "****ORCA TERMINATED NORMALLY****" in line:
                    normal_termination = True
                    break

        if normal_termination is False:
            logger.error("Error occurred during orca calculation.")
            raise RuntimeError("Error occurred during orca calculation")

        # Parse the final single point energy and the Gibbs free energy correction
        # -----------------------------------------------------------------------------------
        gibbs_free_energy = None
        with open("output.out", "r") as out:
            for line in out:
                if "FINAL SINGLE POINT ENERGY" in line:
                    electronic_energy = float(line.split()[-1])
                    mol.properties.set_electronic_energy(electronic_energy, self)
                if "G-E(el)" in line:
                    free_energy_correction = float(line.split()[-4])
                    mol.properties.set_free_energy_correction(free_energy_correction, self)
                if "Final Gibbs free energy" in line:
                    gibbs_free_energy = float(line.split()[-2])

            # Run a sanity check on the parsed data
            if gibbs_free_energy is not None:
                if mol.properties.free_energy_correction is None:
                    raise RuntimeError("Gibbs free energy has been found but G-E(el) has not. This is unexpected.")
                elif not np.isclose(gibbs_free_energy, mol.properties.gibbs_free_energy, rtol=1e-9):
                    raise RuntimeError("Computed Gibbs Free Energy differs from parsed one. This is unexpected.")

        # Parse the Mulliken atomic charges and spin populations
        # -----------------------------------------------------------------------------------
        counter = 0
        mulliken_charges, mulliken_spins = [], []
        spin_available = False
        with open("output.out", "r") as file:
            # Count the number of "MULLIKEN ATOMIC CHARGES" sections in the file
            sections = file.read().count("MULLIKEN ATOMIC CHARGES")

            if sections != 0:

                # Trace back to the beginning of the file
                file.seek(0)

                # Cycle over all the lines of the file
                for line in file:
                    # If a "MULLIKEN ATOMIC CHARGES" section is found, increment the counter
                    if "MULLIKEN ATOMIC CHARGES" in line:
                        counter += 1

                    # If the index of the "MULLIKEN ATOMIC CHARGES" correspond with the last one
                    # proceed with the file parsing else continue
                    if counter == sections:
                        # Check if the section contains also the "SPIN" column (either "SPIN POPULATIONS" or "SPIN DENSITIES")
                        if "SPIN" in line:
                            spin_available = True

                        _ = file.readline()  # Skip the table line

                        # Iterate over the whole section reading line by line
                        while True:
                            buffer = file.readline()
                            if "Sum of atomic charges" in buffer:
                                break
                            else:
                                data = buffer.replace(":", "").split()
                                mulliken_charges.append(float(data[2]))

                                if spin_available:
                                    mulliken_spins.append(float(data[3]))
                                else:
                                    mulliken_spins.append(0.0)
                    else:
                        continue

                    # If break has been called after mulliken has been modified the section end
                    # has been reached, as such, break also from the reading operation
                    if mulliken_charges != []:
                        break

        if mulliken_charges != []:
            mol.properties.set_mulliken_charges(mulliken_charges, self)
            mol.properties.set_mulliken_spin_populations(mulliken_spins, self)

        # Parse the Hirshfeld atomic charges and spin populations
        # -----------------------------------------------------------------------------------
        hirshfeld_charges, hirshfeld_spins = [], []
        with open("output.out", "r") as file:
            for line in file:
                # Read the file until the HIRSHFELD ANALYSIS title is found
                if "HIRSHFELD ANALYSIS" in line:
                    # Discard the following 6 lines to skip formatting and total integrated
                    # densities
                    for i in range(6):
                        _ = file.readline()

                    # Read the whole hirshfeld section until a empty line is found
                    while True:
                        # Read the next line
                        buffer = file.readline()

                        # If the line is empty then break else parse the line
                        if buffer == "\n":
                            break

                        else:
                            data = buffer.split()
                            hirshfeld_charges.append(float(data[2]))
                            hirshfeld_spins.append(float(data[3]))

                elif hirshfeld_charges != []:
                    break

        if hirshfeld_charges != []:
            mol.properties.set_hirshfeld_charges(hirshfeld_charges, self)
            mol.properties.set_hirshfeld_spin_populations(hirshfeld_spins, self)

        # If available parse the section related to the vibrational analysis
        # -----------------------------------------------------------------------------------
        with open("output.out", "r") as file:
            vibrational_data = None

            for line in file:
                if "VIBRATIONAL FREQUENCIES" in line:
                    vibrational_data = VibrationalData()

                    # Discard the following 4 lines to skip formatting
                    for i in range(4):
                        _ = file.readline()

                    # Read the whole vibrational frequencies section
                    while True:
                        # Read the line
                        buffer = file.readline()

                        # Break if the line is empty
                        if buffer == "\n":
                            break

                        # Strip the endline character
                        buffer = buffer.rstrip("\n")

                        # Parse the frequency line and append it to the vibrational_data class
                        substring = buffer.split(":")[-1]

                        # Check if the mode is imaginary and strip the warning
                        if substring.endswith(" ***imaginary mode***"):
                            logger.warning("Imaginary mode detected in frequency analysis.")
                            substring = substring.rstrip(" ***imaginary mode***")

                        # Parse the frequency value
                        frequency = float(substring.rstrip("cm**-1"))
                        vibrational_data.frequencies.append(frequency)

                elif "NORMAL MODES" in line:
                    # Discard the following 6 lines to skip formatting
                    for i in range(6):
                        _ = file.readline()

                    block = 0
                    while True:
                        # Discard the header line of the table block
                        _ = file.readline()

                        # Read the data within the current table block
                        ncoords = 3 * mol.geometry.atomcount
                        modes_left = ncoords - 6 * block

                        # If all the blocks have been already readed, break
                        if modes_left <= 0:
                            break

                        # Compute the number of data columns in the block
                        ncols = 6 if modes_left > 6 else modes_left

                        # Read each vector line by line
                        modes_buffer = [[] for i in range(ncols)]
                        for _ in range(ncoords):
                            sline = file.readline().split()

                            for i, element in enumerate(sline[1::]):
                                modes_buffer[i].append(float(element))

                        # Add all the obtained vectors to the vibrational data class
                        for vector in modes_buffer:
                            vibrational_data.normal_modes.append(np.array(vector))

                        # Increment the block counter
                        block += 1

                elif "IR SPECTRUM" in line:
                    # Discard the following 5 lines to skip formatting
                    for i in range(5):
                        _ = file.readline()

                    while True:
                        # Read the table line by line
                        line = file.readline()

                        # Check if the end of the table has been reached
                        if line == "\n":
                            break

                        # Split the mode index field from the rest of the data
                        sline = line.split(":")

                        # Add the mode index and the transition intensity in km/mol
                        vibrational_data.ir_transitions.append((int(sline[0]), float(sline[1].split()[2])))

                elif "OVERTONES AND COMBINATION BANDS" in line:
                    # Discard the following 5 lines to skip formatting
                    for i in range(5):
                        _ = file.readline()

                    while True:
                        # Read the table line by line
                        line = file.readline()

                        # Check if the end of the table has been reached
                        if line == "\n":
                            break

                        # Split the mode index field from the rest of the data
                        sline = line.split(":")

                        mode_index = [int(x) for x in sline[0].split("+")]
                        transition_intensity = float(sline[1].split()[2])

                        # Add the modes indeces and the transition intensity in km/mol
                        vibrational_data.ir_combination_bands.append(
                            (mode_index[0], mode_index[1], transition_intensity)
                        )

                elif "RAMAN SPECTRUM" in line:
                    # Discard the following 4 lines to skip formatting
                    for i in range(4):
                        _ = file.readline()

                    while True:
                        # Read the table line by line
                        line = file.readline()

                        # Check if the end of the table has been reached
                        if line == "\n":
                            break

                        # Split the mode index field from the rest of the data
                        sline = line.split(":")
                        mode_index = int(sline[0])
                        activity = float(sline[1].split()[1])
                        depolarization = float(sline[1].split()[2])

                        # Add the mode index, activity and depolarization
                        vibrational_data.raman_transitions.append((mode_index, activity, depolarization))

            if vibrational_data is not None:
                mol.properties.set_vibrational_data(vibrational_data, self)

    @property
    def output_suffix(self) -> str:
        """
        Suffix used to compose the name of calculation output files

        Returns
        -------
        str
            The output suffix string
        """
        return self.__output_suffix


class M06(OrcaInput):
    def __init__(self):
        super().__init__(
            method="M062X",
            basis_set="def2-TZVP",
            aux_basis="def2/J",
            solvent="water",
            optionals="DEFGRID3",
        )


class r2SCAN(OrcaInput):
    def __init__(self):
        super().__init__(
            method="r2SCAN-3c",
            basis_set="",
            aux_basis=None,
            solvent="water",
            optionals="",
        )


class CCSD(OrcaInput):
    def __init__(self):
        super().__init__(
            method="DLPNO-CCSD",
            basis_set="Extrapolate(2/3,ANO)",
            aux_basis="AutoAux",
            solvent="water",
            optionals="",
        )
