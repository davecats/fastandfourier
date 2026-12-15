# Tests of the pipe target (src/pipe), against dns-pipe's reference data in
# tests/pipe/data (tests/pipe/reference/README.md).  Each test program takes the
# data directory as its argument and writes nothing there.  The comparison is
# against dns-pipe's own axis rows, so all tests run with CHANNEL_PIPE_AXIS=ref and CHANNEL_PIPE_FFT=ref.

set(PIPE_TEST_DATA ${CMAKE_SOURCE_DIR}/tests/pipe/data)
set(PIPE_TEST_DATA_X6 ${CMAKE_SOURCE_DIR}/tests/pipe/data_x6)

add_library(pipe_test_utils STATIC ${FF_SOURCE_DIR}/pipe/test/pipe_test_utils.f90)
target_link_libraries(pipe_test_utils PUBLIC ff_pipe)

function(add_pipe_test name)
    add_executable(${name} ${FF_SOURCE_DIR}/pipe/test/${name}.f90)
    target_link_libraries(${name} PRIVATE pipe_test_utils)
    add_test(NAME ${name} COMMAND $<TARGET_FILE:${name}> ${PIPE_TEST_DATA}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(${name} PROPERTIES PROCESSORS 1 ENVIRONMENT "CHANNEL_PIPE_AXIS=ref;CHANNEL_PIPE_FFT=ref")
endfunction()

# The end-to-end test drives the whole pipe (MPI included) and writes its
# output files, so each run gets its own working directory.  Besides one rank,
# it runs on several y ranks (CHANNEL_NPY) with different splits
# (CHANNEL_PIPE_YSPLIT), each against the same serial dns-pipe reference, chosen
# so that every special case of the distributed solve occurs (rows of the case:
# iy0 = 0 0 0 2 4 7 10 14 18):
#   npy3 uniform  (first rows 8, 16)    iy0 = 7: the axis closure of a line
#                 takes the equations of its next row from the rank above
#   npy4 uniform  (6, 12, 18)           iy0 = 18: a line starts on the first
#                 row of a rank, the rank below needs its axis row as ghost
#   npy3 3,12                           a two-row rank holding the axis
add_executable(test_pipe_steps ${FF_SOURCE_DIR}/pipe/test/test_pipe_steps.f90)
target_link_libraries(test_pipe_steps PRIVATE pipe_test_utils)

function(add_pipe_steps_test name nprocs data)
    set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name}.run)
    file(MAKE_DIRECTORY ${dir})
    add_test(NAME ${name}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${nprocs} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test_pipe_steps> ${data} ${MPIEXEC_POSTFLAGS}
             WORKING_DIRECTORY ${dir})
    set_tests_properties(${name} PROPERTIES PROCESSORS ${nprocs} ENVIRONMENT "CHANNEL_PIPE_AXIS=ref;CHANNEL_PIPE_FFT=ref;${ARGN}")
endfunction()

add_pipe_steps_test(test_pipe_steps 1 ${PIPE_TEST_DATA})
add_pipe_steps_test(test_pipe_steps_npy2 2 ${PIPE_TEST_DATA} CHANNEL_NPY=2)
add_pipe_steps_test(test_pipe_steps_npy3 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3)
add_pipe_steps_test(test_pipe_steps_npy4 4 ${PIPE_TEST_DATA} CHANNEL_NPY=4)
add_pipe_steps_test(test_pipe_steps_npy3_fft 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=fft)
add_pipe_steps_test(test_pipe_steps_npy3_list 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=3,12)
# The kept factorisations (fixed deltat: from the second step on, every solve
# runs the right-hand side only), alone and with each special case of the y split.
add_pipe_steps_test(test_pipe_steps_reuse 1 ${PIPE_TEST_DATA} CHANNEL_PIPE_REUSE=1)
add_pipe_steps_test(test_pipe_steps_npy3_reuse 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_REUSE=1)
add_pipe_steps_test(test_pipe_steps_npy4_reuse 4 ${PIPE_TEST_DATA} CHANNEL_NPY=4 CHANNEL_PIPE_REUSE=1)
add_pipe_steps_test(test_pipe_steps_npy3_list_reuse 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=3,12 CHANNEL_PIPE_REUSE=1)
# The twisted solve (CHANNEL_PIPE_TWIST=n: the first n y ranks eliminate from
# the axis up): npy3 uniform with n = 1, the axis closure of iy0 = 7 on the
# meeting rank, and with n = 2 across two lower ranks; npy4 meeting in the
# middle; the two-row rank holding the axis below and on the meeting rank.
add_pipe_steps_test(test_pipe_steps_npy2_twist 2 ${PIPE_TEST_DATA} CHANNEL_NPY=2 CHANNEL_PIPE_TWIST=1)
add_pipe_steps_test(test_pipe_steps_npy3_twist1 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_TWIST=1)
add_pipe_steps_test(test_pipe_steps_npy3_twist2 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_TWIST=2)
add_pipe_steps_test(test_pipe_steps_npy4_twist 4 ${PIPE_TEST_DATA} CHANNEL_NPY=4 CHANNEL_PIPE_TWIST=2)
add_pipe_steps_test(test_pipe_steps_npy3_list_twist1 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=3,12 CHANNEL_PIPE_TWIST=1)
add_pipe_steps_test(test_pipe_steps_npy3_list_twist2 3 ${PIPE_TEST_DATA} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=3,12 CHANNEL_PIPE_TWIST=2)

# The x/z split, alone and with the y split, on the second reference case
# (data_x6: 6 axial modes, so they divide over 2 and 3 ranks; nzd = 24).
add_pipe_steps_test(test_pipe_steps_x6 1 ${PIPE_TEST_DATA_X6})
add_pipe_steps_test(test_pipe_steps_x6_npxz2 2 ${PIPE_TEST_DATA_X6} CHANNEL_NPY=1)
add_pipe_steps_test(test_pipe_steps_x6_npxz3 3 ${PIPE_TEST_DATA_X6} CHANNEL_NPY=1)
add_pipe_steps_test(test_pipe_steps_x6_npy2_npxz2 4 ${PIPE_TEST_DATA_X6} CHANNEL_NPY=2)
add_pipe_steps_test(test_pipe_steps_x6_npy3_npxz2 6 ${PIPE_TEST_DATA_X6} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=fft)
add_pipe_steps_test(test_pipe_steps_x6_npy3_npxz2_twist 6 ${PIPE_TEST_DATA_X6} CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=fft CHANNEL_PIPE_TWIST=2)

add_pipe_test(test_pipe_setup)
add_pipe_test(test_pipe_linsolve)
add_pipe_test(test_pipe_flowrate)
add_pipe_test(test_pipe_buildrhs)

# The active scalar (tests/pipe/scalar: the case above with Pr, ri and tbc
# added): one rank writes the reference, the y splits of test_pipe_steps must
# give its fields to round-off (vfield10 and sfield10, after 10 steps).  The
# laminar checks against a 1-D solve are tools/pipe/check_scalar_laminar.py.
add_executable(test_pipe_scalar ${FF_SOURCE_DIR}/pipe/test/test_pipe_scalar.f90)
target_link_libraries(test_pipe_scalar PRIVATE ff_pipe)
find_package(Python3 COMPONENTS Interpreter)

function(add_pipe_scalar_test name tbc nprocs)
    set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name}.run)
    set(ref ${CMAKE_CURRENT_BINARY_DIR}/test_pipe_scalar_${tbc}.run)
    file(MAKE_DIRECTORY ${dir})
    set(run ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${nprocs} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:test_pipe_scalar> ${CMAKE_SOURCE_DIR}/tests/pipe/scalar/${tbc}.in ${PIPE_TEST_DATA}
            ${MPIEXEC_POSTFLAGS})
    if(name STREQUAL "test_pipe_scalar_${tbc}")
        add_test(NAME ${name} COMMAND ${run} WORKING_DIRECTORY ${dir})
        set_tests_properties(${name} PROPERTIES FIXTURES_SETUP pipe_scalar_${tbc})
    else()
        set(cmp ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/compare_fieldfiles.py)
        list(JOIN run " " run_s)
        add_test(NAME ${name} WORKING_DIRECTORY ${dir}
                 COMMAND sh -c "${run_s} && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/compare_fieldfiles.py ${ref}/vfield10.dat vfield10.dat 1e-12 && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/compare_fieldfiles.py ${ref}/sfield10.dat sfield10.dat 1e-12")
        set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED pipe_scalar_${tbc})
    endif()
    set_tests_properties(${name} PROPERTIES PROCESSORS ${nprocs} ENVIRONMENT "${ARGN}")
endfunction()

foreach(tbc flux halfsine temperature)
    add_pipe_scalar_test(test_pipe_scalar_${tbc} ${tbc} 1)
    add_pipe_scalar_test(test_pipe_scalar_${tbc}_npy2 ${tbc} 2 CHANNEL_NPY=2)
    add_pipe_scalar_test(test_pipe_scalar_${tbc}_npy3 ${tbc} 3 CHANNEL_NPY=3)
    add_pipe_scalar_test(test_pipe_scalar_${tbc}_npy4 ${tbc} 4 CHANNEL_NPY=4)
    add_pipe_scalar_test(test_pipe_scalar_${tbc}_npy3_list ${tbc} 3 CHANNEL_NPY=3 CHANNEL_PIPE_YSPLIT=3,12)
    add_pipe_scalar_test(test_pipe_scalar_${tbc}_npy3_reuse ${tbc} 3 CHANNEL_NPY=3 CHANNEL_PIPE_REUSE=1)
    add_pipe_scalar_test(test_pipe_scalar_${tbc}_npy3_twist ${tbc} 3 CHANNEL_NPY=3 CHANNEL_PIPE_TWIST=2)
endforeach()

# The half-sine wall flux (qshape=halfsine; halfsine.in above is flux.in with it):
# laminar flow from initfield.py --amp 0 at Pr 0.005 (diffusion time ~ 3),
# the modes m /= 0 of theta against qw c_m r^|m|/|m| (tools/pipe/check_scalar_halfsine.py).
set(_hs_dir ${CMAKE_CURRENT_BINARY_DIR}/test_pipe_scalar_halfsine_laminar.run)
file(MAKE_DIRECTORY ${_hs_dir})
add_test(NAME test_pipe_scalar_halfsine_laminar WORKING_DIRECTORY ${_hs_dir}
         COMMAND sh -c "cp ${CMAKE_SOURCE_DIR}/tests/pipe/halfsine/cyl.in . && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/initfield.py cyl.in init.dat --amp 0 --noise 0 && ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:ff> pipe ${MPIEXEC_POSTFLAGS} > out.log && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/check_scalar_halfsine.py .")
set_tests_properties(test_pipe_scalar_halfsine_laminar PROPERTIES PROCESSORS 1)

# The convection-velocity statistics (pipe_convvelo): one sample at t = 0.4 of
# a perturbed laminar start field (initfield.py, fixed seed) with the scalar,
# checked by tools/pipe/check_convvelo.py against the field file of that time:
# the cross-correlations, the radial derivatives, the products, and the
# pressure through the mean radial momentum balance.
set(_cv_dir ${CMAKE_CURRENT_BINARY_DIR}/test_pipe_convvelo.run)
file(MAKE_DIRECTORY ${_cv_dir})
add_test(NAME test_pipe_convvelo WORKING_DIRECTORY ${_cv_dir}
         COMMAND sh -c "rm -f convvelo.* vfield* sfield* && cp ${CMAKE_SOURCE_DIR}/tests/pipe/convvelo/cyl.in . && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/initfield.py cyl.in init.dat --amp 0.1 --seed 1 && ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:ff> pipe && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/check_convvelo.py .")
set_tests_properties(test_pipe_convvelo PROPERTIES PROCESSORS 1)

# The space-time correlation (convvelo_stcorr) in the pipe: samples at t = 0.2
# and 0.4, the times of vfield1/2 and sfield1/2; tools/pipe/check_stcorr.py
# recomputes S(kx, lag) at lags 0 and 1 from the field files.
set(_st_dir ${CMAKE_CURRENT_BINARY_DIR}/test_pipe_stcorr.run)
file(MAKE_DIRECTORY ${_st_dir})
add_test(NAME test_pipe_stcorr WORKING_DIRECTORY ${_st_dir}
         COMMAND sh -c "rm -f convvelo.* stcorr.* vfield* sfield* && cp ${CMAKE_SOURCE_DIR}/tests/pipe/stcorr/cyl.in . && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/initfield.py cyl.in init.dat --amp 0.1 --seed 1 && ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:ff> pipe && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/check_stcorr.py .")
set_tests_properties(test_pipe_stcorr PROPERTIES PROCESSORS 1)
# The same without the scalar (nPhi = 0): the layout file must list only the
# velocity profiles and fields that are written; tools/pipe/convvelo_profiles.py
# must read the run.
set(_cvn_dir ${CMAKE_CURRENT_BINARY_DIR}/test_pipe_convvelo_noscalar.run)
file(MAKE_DIRECTORY ${_cvn_dir})
add_test(NAME test_pipe_convvelo_noscalar WORKING_DIRECTORY ${_cvn_dir}
         COMMAND sh -c "rm -f convvelo.* vfield* sfield* && cp ${CMAKE_SOURCE_DIR}/tests/pipe/convvelo_noscalar/cyl.in . && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/initfield.py cyl.in init.dat --amp 0.1 --seed 1 && ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:ff> pipe && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/check_convvelo.py . && ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/pipe/convvelo_profiles.py . profiles.npz")
set_tests_properties(test_pipe_convvelo_noscalar PROPERTIES PROCESSORS 1)
