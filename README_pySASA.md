# pySASA
python small angle scattering analysis (pySASA)

A modular framework for rapid batch data analysis of small-angle scattering (SAS) data based on the separable nonlinear least squares method with a starting guess function.

It is built around a python-C-Fortran structure and allows for parallel fitting of SAS data batches.

The main program is currently executed from within the folder pySASA_v1.0 as $python3 pySASA_GUI.py

Once downloaded, the shell script "Compile_pySASA.sh" must be executed to compile the program code. This should also be done after modification of the C code.

To execute the program an "input.txt" file is needed. This file should be stored in the same folder as where the integrated scattering patterns are found. In this input file, the path to this said loaction needs to be specified, it can however be anywhere on the computer.

pySASA will look for files ending with "input.txt", and if a new input file is save it will be saved as "\<name\>_input.txt".

Example files for spherical- and ellipsoid-shaped distributions are supplied in the .zip. To run these data sets, change the "BaseDir:" variable in these input files to the desired path (ending with "/").

The basis set libraries depend on similar input files. These files contain the limits and grid densities of the included variables. When a model is used, pySASA will search for a .txt file defined by a model key in the folder "BasisSets". Example files for different models are supplied in the .zip file.

During generation of basis sets, some integrals become divergent for certain parameter combinations. These are excluded from the initial guess estimator, but it gives an idea of in which parameter intervals the solution is stable. For example sigma > 0.7/0.8 (on the log scale) gives to wide of a distribution for large precipitates, causing divergence. The local volume variable eta in the structure factor also produces divergent integrals with values above some >0.6/0.7. 

From the gui it should be straight forward to figure out what each button/textbox do. Otherwise, see example input files for structure of the input data. 

To get MPI to work, MPI4PY needs to be installed, the program also save both the basis sets and output data in hdf5 format. Furthermore, MPI is executed with "mpiexec" that needs to be installed.

***Running the scripts without the GUI***
The only work that the GUI actually does is reading and writing the input files, setting paths in the "RunPath.sh" script for basis set library and input file, set number of threads for parallel runs, and adjust linear bounds. Hence, to run the scripts without the GUI, simply set the correct paths in the "RunPath.sh", set the number of threads to use, and adjust the linear bounds if needed (then run ./Compile_pySASA.sh). After this, run either Run_MPI_SAXS.sh or Run_Serial_SAXS.sh.

For more information about pySASA, see Supporting Information for "Pseudo automatic model analysis of smal angle scattering data from precipitation in alloys".



