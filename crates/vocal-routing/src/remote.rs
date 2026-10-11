use crate::RoutingResult;

/// Calls belong to one dedicated control thread. `refresh` updates the vendor's
/// local cache before reads; the controller verifies asynchronous writes.
pub trait RemoteControl: Send {
    fn edition(&mut self) -> RoutingResult<i32>;
    fn version(&mut self) -> RoutingResult<String>;
    fn start_banana(&mut self) -> RoutingResult<()>;
    fn show_banana(&mut self) -> RoutingResult<()>;
    fn refresh(&mut self) -> RoutingResult<()>;
    fn get_float(&mut self, parameter: &str) -> RoutingResult<f32>;
    fn set_floats(&mut self, parameters: &[(String, f32)]) -> RoutingResult<()>;
    fn a1_device(&mut self) -> RoutingResult<Option<String>>;
    fn levels(&mut self) -> (Option<f32>, Option<f32>);
}
