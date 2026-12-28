file(GLOB_RECURSE TURBOLBM_L3_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
list(FILTER TURBOLBM_L3_SRC EXCLUDE REGEX "/rayleigh_benard/|/thermal_particles_validation/|/free_surface_validation/")
turbolbm_add_test(turbolbm_l3_tests SOURCES ${TURBOLBM_L3_SRC} INCLUDES . ../l2 ../l1 .. ARGS --test-suite-exclude=full,freeze LABELS l3)
turbolbm_add_test_entry(turbolbm_l3_full turbolbm_l3_tests ARGS --test-suite=full LABELS phys-full)
turbolbm_add_test_entry(turbolbm_l3_freeze turbolbm_l3_tests ARGS --test-suite=freeze LABELS phys-freeze)

turbolbm_add_test(turbolbm_rayleigh_benard_l3 GLOB rayleigh_benard/test_*.cpp INCLUDES . ../l2 ../l1 ../l1/thermal_core ../l1/thermal_walls .. ARGS --test-suite=full LABELS phys-full)

turbolbm_add_test(turbolbm_thermal_particles_validation_l3 GLOB thermal_particles_validation/test_*.cpp INCLUDES thermal_particles_validation . ../l2 ../l2/particles_blocks ../l1 ../l1/thermal_core ../l1/thermal_walls ../l1/thermal_outlet ../l1/thermal_bodies ../l1/particles_motion ../l1/particles_two_way .. LABELS l3)

turbolbm_add_test(turbolbm_free_surface_validation_l3 GLOB free_surface_validation/test_*.cpp INCLUDES . free_surface_validation ../l2 ../l2/free_surface_blocks ../l1 .. ../l1/free_surface_mass_exchange ../l1/free_surface_conversion ../l1/free_surface_moments LABELS l3)
