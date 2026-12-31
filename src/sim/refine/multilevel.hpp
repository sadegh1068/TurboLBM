#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/fields.hpp"
#include "sim/refine/cell_copy.hpp"
#include "sim/refine/cell_order.hpp"
#include "sim/refine/coupler.hpp"
#include "sim/refine/regrid_plan.hpp"
#include "sim/refine/tile_lists.hpp"
#include "sim/refine/tiles.hpp"

namespace turbolbm::sim::refine {

struct PatchDecl {
    std::uint32_t parent = 0;
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> hi{};
};

struct PatchGeometry {
    std::uint32_t index = 0;
    std::uint32_t parent = 0;
    std::uint32_t level = 0;
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> hi{};
    std::array<std::uint32_t, 3> lo_padded{};
    std::array<std::uint32_t, 3> hi_padded{};
    std::array<std::uint32_t, 3> interior{};
    std::array<std::uint32_t, 3> pad_lo{};
    std::array<std::uint32_t, 3> pad_hi{};
    std::array<std::uint32_t, 3> shape{};
    std::array<bool, 3> periodic{true, true, true};
    std::array<bool, 6> touches_outer{false, false, false, false, false, false};
    std::array<double, 3> cell_lo_0{-0.5, -0.5, -0.5};
    double dx = 1.0;

    std::array<double, 3> coord0(std::uint32_t ix, std::uint32_t iy, std::uint32_t iz) const {
        return {
            cell_lo_0[0] + (static_cast<double>(static_cast<std::int64_t>(ix) - pad_lo[0]) + 0.5) * dx,
            cell_lo_0[1] + (static_cast<double>(static_cast<std::int64_t>(iy) - pad_lo[1]) + 0.5) * dx,
            cell_lo_0[2] + (static_cast<double>(static_cast<std::int64_t>(iz) - pad_lo[2]) + 0.5) * dx,
        };
    }
};

std::vector<PatchGeometry> build_patch_hierarchy(
    std::array<std::uint32_t, 3> root_shape,
    int dim,
    std::array<bool, 3> periodic,
    std::span<const PatchDecl> decls);

double level_bulk_rate(double root_omega_2, std::uint32_t level);

model::ModelConfig scale_model_config(
    const model::ModelConfig& root_cfg,
    const Lattice& lat,
    const PatchGeometry& geom,
    bool keep_open,
    double root_viscosity,
    const std::string& collision_kind,
    std::optional<double> mrt_magic,
    const std::string& mrt_preset,
    std::optional<double> mrt_bulk_visc);

PatchGeometry tile_level_geometry(const TileSpec& spec);                          // the grid in memory of a level of tiles, for PatchSetup::geom and scale_model_config; its index is its level
std::uint32_t tile_work_group(const TileSpec& spec, std::uint32_t wanted);        // `wanted`, or a size with which whole work groups end at the end of a tile

// The cells of the tiles in use of a level, tiles in ascending id: components first, then tiles, then z, y, x of `shape`.
struct TileArray {
    std::vector<std::uint32_t> ids;
    std::array<std::uint32_t, 3> shape{};
    std::uint32_t components = 0;
    model::Elem elem = model::Elem::f32;
    std::vector<std::byte> bytes;
};

/* The grids of a refined run and their steps. They are either fixed patches, or levels of tiles that can change during the run (adaptive refinement).

   Levels of tiles. Setups: the unrefined grid, then one per level 1, 2, ... with `tiles` set, geom = tile_level_geometry(*tiles) and model_cfg = scale_model_config(.., geom, ..). Patch l is then level l.
   A list of sets has one entry per level of tiles: levels[l - 1] holds tile ids of level l (TileGrid::id).
     start   assign_tiles(levels), upload_initial(0, ..), upload_tiles(l, ..) for every level and field, setup()
     run     run(n), set_tiles(levels), run(n), ...
     read    read_tiles(l, "u")
   Inside run() the levels exchange only what the next steps need. After it covered cells may hold old values and ghost cells may be missing; whatever reads or changes the state through this class makes
   them valid first. Take driver(l) again after every run(): one kept from before throws while covered cells of its level are due, but it does not know about missing ghost cells. Cell types change through
   upload_initial(), upload_tiles() and set_tile_cell_types() only, never through a driver. Tiles hold fluid cells and walls at rest. */
class MultiLevelEngine {
public:
    struct PatchSetup {
        PatchGeometry geom;
        model::ModelConfig model_cfg;
        DriverOptions driver_opt;
        double tau = 0.6;
        std::array<double, 3> body_force{0.0, 0.0, 0.0};
        std::optional<TileSpec> tiles;   // this is the level tiles->level
    };

    MultiLevelEngine(
        backend::Device& dev,
        const model::ModuleRegistry& modules,
        std::vector<PatchSetup> patches);
    ~MultiLevelEngine();
    MultiLevelEngine(const MultiLevelEngine&) = delete;
    MultiLevelEngine& operator=(const MultiLevelEngine&) = delete;

    std::size_t patch_count() const { return patches_.size(); }
    const PatchGeometry& geometry(std::size_t patch) const;
    Driver& driver(std::size_t patch);
    const BuiltModel& built_model(std::size_t patch) const;

    void upload_initial(std::size_t patch, std::string_view field, std::span<const std::byte> data);

    void setup();

    std::vector<RawState> raw_states();
    void restore(std::span<const RawState> states);   // with levels of tiles after assign_tiles() with the same tiles in the same slots

    /* For levels of tiles only: about `more` steps follow (none, or at least two; fewer than announced may come, but not one alone), and until they are done the state is neither read nor changed. After `until_read` steps from now on the caller reads it.
       An error inside run() can leave the levels at different steps. Until setup(), run() and set_tiles() are then refused; the fields can be read, each level at its own step,
       and cells of a level that lie below tiles of the next one can hold values of an earlier step. */
    void run(std::uint64_t coarse_steps, std::uint64_t more = 0, std::uint64_t until_read = ~std::uint64_t{0});

    void finish();
    void require_healthy();

    std::uint64_t step() const;
    std::uint64_t known_step() const;   // step(); after a failure the last step of the run that surely ended on every grid
    void check_usable() const;   // refuses after a failure on any grid
    std::uint64_t patch_step(std::size_t patch) const;
    bool started() const;

    HostArray read_field(std::size_t patch, std::string_view field, bool include_ghost = false);

    void set_parameter(std::string_view name, std::vector<double> value);

    std::vector<Warning> warnings() const;

    std::string describe() const;

    std::size_t tile_levels() const { return patches_.size() > 1 && patches_[1].tiles ? patches_.size() - 1 : 0; }
    const TileGrid& tile_grid(std::size_t level) const;   // from level 1 on
    LevelLoad tile_load(std::size_t level) const;         // without LevelLoad::alone

    /* The cell types of the stored cells of one tile, x fastest, given as plain fluid. Asked for every tile of a level, in use or not, or only for those in `listed`, before the first step or change that needs
       them. A tile in use at the start keeps what upload_tiles gave. The words are final, so they contain the tag of cells next to a wall; in the outermost layer of the tile the tags may be wrong. */
    using TileCellTypes = std::function<void(std::uint32_t level, std::uint32_t id, std::span<std::byte> words)>;
    using ListedTiles = std::function<std::vector<std::uint32_t>(std::uint32_t level)>;
    void set_tile_cell_types(TileCellTypes words, ListedTiles listed = {});

    void assign_tiles(std::span<const std::vector<std::uint32_t>> levels);   // into slots 0, 1, ... in this order; the cells hold nothing until setup()
    void upload_tiles(std::size_t level, std::string_view field, std::span<const std::byte> data);   // components first, then the tiles by slot, then z, y, x of a tile with its ghost layers
    /* Changes the tiles. The interior cells of a tile that stays keep their values bit for bit, and a new tile is filled from its parent. What can refuse the sets does so before anything changes: an unknown
       or repeated id, more tiles than slots, sets that are not nested. A later error loses the state. Returns the change of every level. */
    std::vector<TileChange> set_tiles(std::span<const std::vector<std::uint32_t>> levels);
    TileArray read_tiles(std::size_t level, std::string_view field, bool include_ghost = false);     // of the ghost cells only the inner layer is valid

    // For tests.
    void set_full_coupling(bool on) { full_coupling_ = on; }              // the whole exchange in every step, the reference for everything that a step leaves out
    void set_links(bool on) { use_links_ = on; }                          // off: ghost cells between tiles are copied before every step
    void set_plain_worth(std::uint64_t steps) { plain_worth_ = steps; }   // so many steps ahead put the finest level into the plain order
    std::uint64_t order_changes() const { return order_changes_; }
    void set_spoil_due(bool on) { spoil_due_ = on; }                      // covered cells that a run leaves with old values become NaN
    void set_before_step(std::function<void(std::size_t level)> f) { before_step_ = std::move(f); }
    bool cells_due() const;                                               // covered cells hold old values
    std::uint64_t resting_items(std::size_t level) const { return cells_rest(patches_.at(level)) ? patches_[level].rest_items : 0; }   // the work items that the next step inside run() leaves out

private:
    struct TileLevel {
        TileLevel(const TileSpec& spec, bool lagged) : grid(spec), lists(spec, lagged ? 3 : 2) {}
        bool whole() const { return grid.spec().whole; }
        TileGrid grid;
        TileLists lists;
        std::uint32_t work_group = 64;
        bool snapshot = false;                        // slot 1 of the coupler holds the present state of the parent but for the covered cells
        std::map<std::uint32_t, std::vector<std::byte>> solid;   // the cell types of the tiles, in use or not, that hold a cell that is not plain fluid
        bool typed = false;                           // the field celltype holds `solid`: everywhere, or in the tiles in use of a level in slots
        KeptCells kept;                               // kept_of() this level

        // Stored whole.
        std::uint64_t first_items = 0, all_items = 0; // work items of a step without and with the outer ghost layer

        // Stored in slots.
        std::unique_ptr<CellCopier> copier;
        std::unique_ptr<backend::Buffer> cells, neighbours;      // the lists of CellCopier::copy_siblings
        std::size_t ghosts = 0;                       // ghost cells of a tile
        bool siblings = false;                        // two tiles in use touch
        std::vector<std::uint32_t> links;             // the content of `neighbours`
        bool linked = false;                          // during a run the cells of touching tiles stream into each other, and the ghost cells between them rest
        enum class Due { nothing, siblings, all } due = Due::nothing;                       // the ghost cells that a reader needs first: those between tiles, or all
        TileRim rim;
        bool rim_stale = true;                        // the tiles have changed since `rim` was made
        std::array<std::unique_ptr<backend::Buffer>, 2> link_slots, edge_slots;             // by set of populations f, g: TileLists::link_slots, edge_slots
        std::array<std::size_t, 2> link_count{}, edge_count{};
        std::array<std::array<std::unique_ptr<backend::Buffer>, 2>, 2> slots;               // by set of populations, then TileLists::sibling_slots without and with `all`; not used with a gradient field
        std::array<std::array<std::size_t, 2>, 2> slot_count{};
        enum class Inner { unknown, rewritten, stepped, current } inner = Inner::unknown;   // the inner ghost layer; rewritten: a restriction into the level came last
        int layers = 0;                               // so many ghost layers, from the inner one on, hold the state of the cells they stand for
    };
    struct PatchNode {
        PatchGeometry geom;
        double tau = 0.6;
        double tau_T = 0.0;
        double tau2 = 0.0;
        bool has_g = false;
        std::array<double, 3> body_force{0.0, 0.0, 0.0};
        std::unique_ptr<BuiltModel> built;
        std::unique_ptr<Driver> drv;
        std::unique_ptr<FieldAccess> access;
        std::unique_ptr<RefinementCoupler> coupler;
        std::vector<std::size_t> children;
        backend::Event last_f2c;
        std::unique_ptr<TileLevel> tiles;             // null for the unrefined grid and for patches
        std::uint64_t rest_items = 0, root_items = 0; // the first work items of a step, whose cells all rest during run(); all of them on the unrefined grid, 0: its cells are not listed
        bool restricted_all = true;                   // since its last step every covered cell holds the state of the level below
    };

    static CouplerSpec coupler_spec(const PatchNode& par, const PatchNode& node);   // between the grid `par` and its patch `node`
    void check_memory(backend::Device& dev) const;

    // One step of a grid: snapshot, step, snapshot, then twice fill_ghosts and a step of every patch in it, and restrict_child.
    void advance_one(std::size_t idx);
    std::vector<backend::Event> snapshot(PatchNode& par, int slot, backend::Deps deps);   // one event per patch in `par`
    void fill_ghosts(PatchNode& ch, float alpha, backend::Deps deps);                     // alpha: the time between the two snapshots
    void restrict_child(PatchNode& par, PatchNode& ch, backend::Deps deps);
    void mark_edges(PatchNode& par);
    void patches_first(const std::function<void(PatchNode&, std::size_t)>& start);
    void collect_child_f2c_events(std::size_t idx, std::vector<backend::Event>& out) const;

    // Levels of tiles. All share one queue, which runs in order. A step (multilevel_tile_steps.cpp):
    void run_tiles(std::uint64_t coarse_steps, std::uint64_t more, std::uint64_t until_read);
    void advance_level(std::size_t level);
    void step_level(PatchNode& node, std::size_t level);
    void ghosts_from_parent(PatchNode& ch, float alpha, bool inner_only = false);
    void sync_siblings(PatchNode& node);
    void mark_level(std::size_t level);
    void restrict_level(std::size_t level, bool every_cell);   // into this level from the one below
    backend::Event restrict_from(PatchNode& par, PatchNode& ch, backend::Buffer& f, backend::Buffer* g, bool shell_only);
    void limit_cells(PatchNode& node);
    bool restrict_all(std::size_t level) const;
    bool cells_rest(const PatchNode& par) const;
    bool walls_listed() const;
    bool idle(const PatchNode& node) const { return node.tiles && node.tiles->grid.active() == 0; }
    bool whole_ghosts(const PatchNode& node) const { return full_coupling_ || node.drv->observed(); }   // both ghost layers before every step: a consumer may read them right after it
    /* The eddy viscosity of the WALE model and the strain of the hybrid collision (HRR) come from the velocity one step before, so what a step reads reaches one cell farther. */
    static bool lagged_gradient(const BuiltModel& built);

    // Between the end of run() and the next call that reads or changes the state.
    void check_state() const;                                  // refuses after a change of the tiles that failed half-way
    void check_in_step(bool open = false) const;
    void make_valid();
    void restrict_covered();
    void settle(std::size_t level);
    void settle_ghosts(std::size_t level);
    void fill_due_ghosts(std::size_t level);
    void link_level(PatchNode& node);
    void unlink_level(PatchNode& node);
    void shut(bool on);
    struct Inside {                                            // the engine works on the levels itself; after it their drivers are shut if cells are due
        explicit Inside(MultiLevelEngine& engine) : e(engine) { e.shut(false); }
        ~Inside() { e.shut(e.cells_due() || e.old_cells_ || e.mixed_order_); }
        Inside(const Inside&) = delete;
        Inside& operator=(const Inside&) = delete;
        MultiLevelEngine& e;
    };
    void spoil_due_cells();

    /* With every tile of all levels in use only the finest level steps, and nothing reads it until the next restriction. Before a long time without one its cells are put into the order of a uniform grid,
       which is about 1 % faster. */
    bool finest_alone() const;
    std::uint64_t steps_alone(bool beyond) const;
    void to_plain();
    void to_bricks();
    void change_order(bool plain);

    // The tiles and their lists (multilevel_tiles.cpp).
    void prepare_tiles(backend::Device& dev, const model::ModuleRegistry& modules, std::vector<PatchSetup>& setups);
    void init_tiles(backend::Device& dev, PatchNode& node, const TileSpec& spec, std::uint32_t work_group);
    void setup_tiles();
    CellFields cell_fields(PatchNode& node) const;
    RefinementCoupler::FillFields fill_fields(PatchNode& par, PatchNode& ch) const;
    struct TileInstall {
        TileTables tables;
        std::vector<std::uint32_t> neighbours;
    };
    TileInstall install_for(const PatchNode& node, const TileGrid& grid, const TileGrid* parent) const;
    void install_tiles(PatchNode& node, const TileInstall& t);
    std::optional<model::CellRowsTable> rows_of(std::size_t level, std::span<const TileGrid> grids) const;
    void install_rows(std::size_t level, const std::optional<model::CellRowsTable>& rows);
    std::vector<TileGrid> grids_for(std::span<const std::vector<std::uint32_t>> levels) const;
    void move_tiles(PatchNode& node, std::span<const TileMove> moves);
    void type_slots(PatchNode& node, const TileChange& change);
    void rest_cells(PatchNode& node, std::uint64_t first);
    void rest_unused_slots(PatchNode& node);

    // The state of a level of tiles in a checkpoint: the tiles in use by slot, each with its ghost layers, in either form of storage.
    // The host holds one field of a level with all its cells at a time: pack() shortens a field, unpacked() leaves the fields but the cell types empty, and unpack() writes the tiles in use into the cells of the level.
    void pack(const PatchNode& node, const model::FieldSpec& field, std::vector<std::byte>& bytes) const;
    RawState unpacked(PatchNode& node, const RawState& s);
    void unpack(const PatchNode& node, const RawState& s, std::string_view field, std::vector<std::byte>& level) const;
    void restore_tiles(std::span<const RawState> states);

    // Walls in tiles.
    void list_walls(PatchNode& node);                                            // TileLevel::solid without the tiles in use
    void add_walls(PatchNode& node, std::span<const std::byte> boxes);           // from the cell types of the tiles in use
    std::vector<std::byte> whole_types(PatchNode& node);                         // list_walls, and the field celltype without the tiles in use
    void type_level(PatchNode& node);
    void retag_walls(PatchNode& node);
    KeptCells kept_of(std::size_t level);
    bool kept_changed();
    void refresh_walls();

    std::vector<PatchNode> patches_;
    bool started_ = false;
    bool buoyant_ = false;                 // set up with beta and gravity other than 0: the couplers have the buoyant force
    bool beta_acts_ = false, gravity_acts_ = false;   // the present values

    // Levels of tiles.
    backend::Device* dev_ = nullptr;
    TileCellTypes tile_words_;
    ListedTiles listed_tiles_;
    std::vector<std::uint64_t> health_;    // by level: the steps between two health checks, 0: none
    bool all_whole_ = false;               // every level is stored whole
    bool tile_walls_ = false;              // a tile holds, or has held, a cell that is not plain fluid
    bool walls_changed_ = false;           // walls or the cell types of the unrefined grid have changed since kept_changed()
    bool kept_stale_ = false;              // TileLevel::kept has changed since the lists were installed
    std::size_t half_moved_ = 0;           // the level whose change is under way or has failed half-way
    bool out_of_step_ = false;             // run_tiles() is under way or has thrown
    bool open_ = false;                    // the last run() announced more steps
    bool old_cells_ = false;               // run() has thrown after its last step, and the covered cells could not be made valid
    std::uint64_t steps_left_ = 0;         // after the present one of this run()
    bool asked_ = false;                   // make_valid() was called since the last run()
    std::uint64_t asked_in_row_ = 0;       // before so many calls of run() in a row it was
    std::unique_ptr<CellOrder> order_;
    bool plain_ = false;                   // the finest level is in the plain order
    bool plain_off_ = false;               // there was no memory for it
    bool mixed_order_ = false;             // a change of the order is under way or has failed half-way
    std::uint64_t order_changes_ = 0;
    std::uint64_t plain_worth_ = 700;      // the way there and back takes the time of about five steps of the level
    std::uint64_t quiet_ = 0;              // steps of the finest level since the state was last read, but for reads at planned_read_
    std::uint64_t gap_ = 0;                // `quiet_` before that read
    std::uint64_t planned_read_ = ~std::uint64_t{0};
    bool full_coupling_ = false, use_links_ = true, spoil_due_ = false;
    std::function<void(std::size_t)> before_step_;
};

}
