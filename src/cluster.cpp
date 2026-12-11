#include "cluster.h"

#ifdef USE_MPI
  #include <mpi.h>
#endif

#include <climits>
#include <cmath>
#include <cstdlib>

ClusterContext ClusterContext::init(int argc, char** argv) {
    ClusterContext ctx;

#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.size);

    // Split by shared memory (one comm per machine) so we can find the local
    // rank 0 that will drive this machine's display.
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &ctx.local_rank);

    // Local rank 0 on each machine drives the display; the rest are compute.
    // VIZ_LOCAL_WALL=1 forces every rank to be a display (single-machine test).
    const char* local_wall = std::getenv("VIZ_LOCAL_WALL");
    const bool force_display = local_wall != nullptr && std::atoi(local_wall) != 0;
    ctx.role = (force_display || ctx.local_rank == 0) ? Role::Display : Role::Compute;

    MPI_Comm my_comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, ctx.role == Role::Display ? 0 : 1, ctx.rank, &my_comm);
    if (ctx.role == Role::Display) {
        ctx.display_comm = my_comm;
        MPI_Comm_rank(ctx.display_comm, &ctx.display_rank);
    } else {
        MPI_Comm_free(&my_comm);   // compute ranks have no collective of their own yet
    }

    MPI_Comm_free(&node_comm);

    int my_disp = (ctx.role == Role::Display) ? 1 : 0;
    int display_count = 0;
    MPI_Allreduce(&my_disp, &display_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    const int compute_count = ctx.size - display_count;

    // Display root = lowest world rank among displays.
    int min_display = (ctx.role == Role::Display) ? ctx.rank : INT_MAX;
    MPI_Allreduce(&min_display, &ctx.display_root_rank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    // Builder = lowest compute rank if any exist, else the display root.
    if (compute_count > 0) {
        int min_compute = (ctx.role == Role::Compute) ? ctx.rank : INT_MAX;
        MPI_Allreduce(&min_compute, &ctx.builder_rank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    } else {
        ctx.builder_rank = ctx.display_root_rank;
    }

    ctx.grid_cols = static_cast<int>(std::ceil(std::sqrt((double)display_count)));
    ctx.grid_rows = (display_count + ctx.grid_cols - 1) / ctx.grid_cols;

#else
    (void)argc; (void)argv;
    ctx.role = Role::Display;
#endif

    return ctx;
}

void ClusterContext::share_tile_dimensions(int local_w, int local_h) {
    int dims[2] = { local_w, local_h };
#ifdef USE_MPI
    MPI_Bcast(dims, 2, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    tile_width    = dims[0];
    tile_height   = dims[1];
    global_width  = tile_width  * grid_cols;
    global_height = tile_height * grid_rows;
}



bool ClusterContext::all_true(bool local) const {
    int v = local ? 1 : 0;
#ifdef USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    return v != 0;
}

void ClusterContext::finalize() const {
#ifdef USE_MPI
    MPI_Finalize();
#endif
}


void ClusterContext::broadcast_bytes(void* data, int bytes, int root) const {
#ifdef USE_MPI
  MPI_Bcast(data, bytes, MPI_BYTE, root, display_comm);
#else
  (void)data; (void)bytes; (void)root;
#endif
}

void ClusterContext::broadcast_world_bytes(void* data, int bytes, int root) const {
#ifdef USE_MPI
  MPI_Bcast(data, bytes, MPI_BYTE, root, MPI_COMM_WORLD);
#else
  (void)data; (void)bytes; (void)root;
#endif
}
