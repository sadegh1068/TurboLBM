file(GLOB_RECURSE TURBOLBM_L2_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
list(FILTER TURBOLBM_L2_SRC EXCLUDE REGEX "/tests/l2/(blocks|blocks_force|free_surface_blocks|image_output|merged_exchange|momentum_drift|particles_blocks|render_isosurface|render_optics|render_particles|render_rays|render_read_only|render_walls|thermal_blocks|thermal_bodies)/")
set(TURBOLBM_L2_INC . ../l1 ..)
turbolbm_add_test(turbolbm_l2_tests SOURCES ${TURBOLBM_L2_SRC} INCLUDES ${TURBOLBM_L2_INC} ARGS --test-suite-exclude=matrix,long LABELS l2)
turbolbm_add_test_entry(turbolbm_l2_matrix turbolbm_l2_tests ARGS --test-suite=matrix LABELS matrix)
turbolbm_add_test_entry(turbolbm_l2_long turbolbm_l2_tests ARGS --test-suite=long LABELS matrix)

add_subdirectory(momentum_drift)

turbolbm_add_test(turbolbm_m26_l2_tests GLOB blocks/test_*.cpp INCLUDES ${TURBOLBM_L2_INC} ARGS --test-suite-exclude=matrix,devices2 LABELS l2)
turbolbm_add_test_entry(turbolbm_m26_matrix turbolbm_m26_l2_tests ARGS --test-suite=matrix LABELS matrix)
turbolbm_add_test_entry(turbolbm_m26_devices2 turbolbm_m26_l2_tests ARGS --test-suite=devices2 LABELS devices2 NO_GUARD)

turbolbm_add_test(turbolbm_thermal_blocks_l2 GLOB thermal_blocks/test_*.cpp INCLUDES . thermal_blocks ../l1 ../l1/thermal_core ../l1/thermal_walls ../l1/thermal_outlet .. LABELS l2)
turbolbm_add_test(turbolbm_particles_blocks_l2 GLOB particles_blocks/test_*.cpp INCLUDES . particles_blocks ../l1 .. ARGS --test-suite-exclude=matrix LABELS l2)
turbolbm_add_test_entry(turbolbm_particles_blocks_l2_matrix turbolbm_particles_blocks_l2 ARGS --test-suite=matrix LABELS matrix)
turbolbm_add_test(turbolbm_free_surface_blocks_l2 GLOB free_surface_blocks/test_*.cpp INCLUDES . free_surface_blocks ../l1 .. ../l1/free_surface_mass_exchange ../l1/free_surface_conversion ../l1/free_surface_moments LABELS l2)
turbolbm_add_test(turbolbm_thermal_bodies_l2 GLOB thermal_bodies/test_*.cpp INCLUDES . thermal_bodies thermal_blocks ../l1 ../l1/thermal_core ../l1/thermal_walls ../l1/thermal_outlet ../l1/thermal_bodies .. LABELS l2)

if(TURBOLBM_GRAPHICS)
  turbolbm_add_test(turbolbm_render_read_only_l2 GLOB render_read_only/test_*.cpp INCLUDES . ../l1 ../l1/render_read_only .. ARGS --test-suite-exclude=full LABELS l2)
  turbolbm_add_test_entry(turbolbm_render_read_only_l2_full turbolbm_render_read_only_l2 ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_image_output_l2 GLOB image_output/test_*.cpp INCLUDES . ../l1 ../l1/api ../l1/free_surface_api ../l1/image_output image_output ../l0/image_output .. ARGS --test-suite-exclude=full LABELS l2)
  find_package(ZLIB)
  if(ZLIB_FOUND)
    target_link_libraries(turbolbm_image_output_l2 PRIVATE ZLIB::ZLIB)
    target_compile_definitions(turbolbm_image_output_l2 PRIVATE TURBOLBM_M66B_TEST_ZLIB=1)
  endif()
  turbolbm_add_test_entry(turbolbm_image_output_l2_full turbolbm_image_output_l2 ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_render_walls_img GLOB render_walls/test_img_*.cpp INCLUDES . ../l1 ../l1/render_read_only ../l1/render_walls ../l0/render_walls .. LINK turbolbm_sim turbolbm_render LABELS img)
  turbolbm_add_test(turbolbm_render_isosurface_img GLOB render_isosurface/test_*.cpp INCLUDES . ../l1 ../l1/render_read_only ../l1/render_walls ../l1/render_isosurface ../l0/render_walls ../l0/render_isosurface .. LINK turbolbm_sim turbolbm_render
                ARGS --test-suite-exclude=full LABELS img)
  turbolbm_add_test_entry(turbolbm_render_isosurface_img_full turbolbm_render_isosurface_img ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_render_particles_img GLOB render_particles/test_img_*.cpp INCLUDES . ../l1 ../l1/render_read_only ../l1/render_walls ../l1/render_particles ../l0/render_walls ../l0/render_particles .. LINK turbolbm_sim turbolbm_render
                ARGS --test-suite-exclude=full LABELS img)
  turbolbm_add_test_entry(turbolbm_render_particles_img_full turbolbm_render_particles_img ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_render_rays_img GLOB render_rays/test_*.cpp INCLUDES . ../l1 ../l1/render_read_only ../l1/render_walls ../l1/render_isosurface ../l1/render_rays ../l0/render_walls ../l0/render_isosurface ../l0/render_rays .. LINK turbolbm_sim turbolbm_render LABELS img)
  set(TURBOLBM_RENDER_OPTICS_INC . render_optics ../l1 ../l1/render_read_only ../l1/render_walls ../l1/render_isosurface ../l1/render_rays ../l0/render_walls ../l0/render_isosurface ../l0/render_rays ../l0/render_optics ..)
  turbolbm_add_test(turbolbm_render_optics_img GLOB render_optics/test_img_*.cpp INCLUDES ${TURBOLBM_RENDER_OPTICS_INC} LINK turbolbm_sim turbolbm_render LABELS img)
  turbolbm_add_test(turbolbm_render_optics_l2 GLOB render_optics/test_l2_*.cpp INCLUDES ${TURBOLBM_RENDER_OPTICS_INC} LINK turbolbm_sim turbolbm_render ARGS --test-suite-exclude=full LABELS l2)
  turbolbm_add_test_entry(turbolbm_render_optics_l2_full turbolbm_render_optics_l2 ARGS --test-suite=full LABELS phys-full)
endif()

turbolbm_add_test(turbolbm_merged_exchange_l2 GLOB merged_exchange/test_*.cpp merged_exchange/harness_*.cpp
              INCLUDES . merged_exchange thermal_blocks particles_blocks free_surface_blocks ../l1 ../l1/thermal_core ../l1/thermal_walls ../l1/thermal_outlet ../l1/free_surface_mass_exchange ../l1/free_surface_conversion ../l1/free_surface_moments ..
              ARGS --test-suite-exclude=devices2 LABELS l2)
turbolbm_add_test_entry(turbolbm_merged_exchange_l2_devices2 turbolbm_merged_exchange_l2 ARGS --test-suite=devices2 LABELS devices2 NO_GUARD)
