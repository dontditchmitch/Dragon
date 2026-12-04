//! Fail-closed distributed coordination safety state machine.
//!
//! Network elections remain disabled until authenticated transport and durable
//! consensus state are integrated. Discovery is never trusted membership.
use std::collections::BTreeSet;
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogPosition { pub term: u64, pub index: u64 }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Election { pub term: u64, pub candidate: Uuid, pub votes: BTreeSet<Uuid>, pub quorum: usize }
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElectionError { UnknownMember, StaleTerm, StaleLog, AlreadyVoted, InvalidQuorum, NotCandidate, InsufficientQuorum, CommitRegression, InvalidHardState }

#[derive(Clone, Debug)]
pub struct Coordination {
    local_id: Uuid, members: BTreeSet<Uuid>, term: u64, voted_for: Option<Uuid>,
    commit_index: u64, leader: Option<Uuid>, election: Option<Election>,
}
impl Coordination {
    pub fn new(local_id: Uuid, members: impl IntoIterator<Item=Uuid>) -> Result<Self,ElectionError> {
        let members: BTreeSet<_> = members.into_iter().collect();
        if !members.contains(&local_id) { return Err(ElectionError::UnknownMember); }
        if members.is_empty() { return Err(ElectionError::InvalidQuorum); }
        Ok(Self { local_id, members, term:0, voted_for:None, commit_index:0, leader:None, election:None })
    }
    /// Restore hard state after restart. Prior leadership and in-flight votes are never resumed.
    pub fn restore(local_id:Uuid, members:impl IntoIterator<Item=Uuid>, term:u64, voted_for:Option<Uuid>, commit_index:u64) -> Result<Self,ElectionError> {
        let mut state=Self::new(local_id,members)?;
        if voted_for.is_some_and(|candidate| !state.members.contains(&candidate)) { return Err(ElectionError::InvalidHardState); }
        state.term=term; state.voted_for=voted_for; state.commit_index=commit_index;
        Ok(state)
    }
    pub fn term(&self)->u64 { self.term }
    pub fn leader(&self)->Option<Uuid> { self.leader }
    pub fn commit_index(&self)->u64 { self.commit_index }
    pub fn voted_for(&self)->Option<Uuid> { self.voted_for }
    pub fn quorum(&self)->usize { self.members.len()/2+1 }
    pub fn members(&self)->&BTreeSet<Uuid> { &self.members }
    pub fn begin_election(&mut self,_last_log:&LogPosition)->Result<&Election,ElectionError> {
        self.term=self.term.checked_add(1).ok_or(ElectionError::StaleTerm)?;
        self.voted_for=Some(self.local_id); self.leader=None;
        let mut votes=BTreeSet::new(); votes.insert(self.local_id);
        let quorum=self.quorum();
        self.election=Some(Election{term:self.term,candidate:self.local_id,votes,quorum});
        if quorum==1 { self.leader=Some(self.local_id); }
        Ok(self.election.as_ref().expect("election initialized"))
    }
    pub fn request_vote(&mut self,term:u64,candidate:Uuid,candidate_log:&LogPosition,local_log:&LogPosition)->Result<bool,ElectionError> {
        if !self.members.contains(&candidate) { return Err(ElectionError::UnknownMember); }
        if term<self.term { return Err(ElectionError::StaleTerm); }
        if term>self.term { self.term=term; self.voted_for=None; self.leader=None; self.election=None; }
        if (candidate_log.term,candidate_log.index)<(local_log.term,local_log.index) { return Err(ElectionError::StaleLog); }
        if self.voted_for.is_some_and(|voter| voter!=candidate) { return Err(ElectionError::AlreadyVoted); }
        self.voted_for=Some(candidate); Ok(true)
    }
    pub fn record_vote(&mut self,term:u64,voter:Uuid)->Result<bool,ElectionError> {
        if !self.members.contains(&voter) { return Err(ElectionError::UnknownMember); }
        let election=self.election.as_mut().ok_or(ElectionError::NotCandidate)?;
        if term!=self.term || term!=election.term { return Err(ElectionError::StaleTerm); }
        election.votes.insert(voter);
        if election.votes.len()>=election.quorum { self.leader=Some(self.local_id); Ok(true) } else { Ok(false) }
    }
    pub fn advance_commit(&mut self,index:u64,acks:&BTreeSet<Uuid>)->Result<(),ElectionError> {
        if self.leader!=Some(self.local_id) { return Err(ElectionError::NotCandidate); }
        if index<self.commit_index { return Err(ElectionError::CommitRegression); }
        if acks.iter().any(|id|!self.members.contains(id)) { return Err(ElectionError::UnknownMember); }
        if acks.len()<self.quorum() { return Err(ElectionError::InsufficientQuorum); }
        self.commit_index=index; Ok(())
    }
    pub fn observe_higher_term(&mut self,term:u64)->Result<(),ElectionError> {
        if term<=self.term { return Err(ElectionError::StaleTerm); }
        self.term=term; self.voted_for=None; self.leader=None; self.election=None; Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn cluster()->(Coordination,Uuid,Uuid,Uuid) {
        let a=Uuid::new_v4();let b=Uuid::new_v4();let c=Uuid::new_v4();
        (Coordination::new(a,[a,b,c]).unwrap(),a,b,c)
    }
    #[test] fn three_node_election_needs_majority() {
        let(mut s,_,b,_)=cluster();s.begin_election(&LogPosition{term:0,index:0}).unwrap();
        assert!(s.record_vote(s.term(),b).unwrap());assert!(s.leader().is_some());
    }
    #[test] fn two_node_cluster_needs_both() {
        let a=Uuid::new_v4();let b=Uuid::new_v4();let mut s=Coordination::new(a,[a,b]).unwrap();
        s.begin_election(&LogPosition{term:0,index:0}).unwrap();assert_eq!(s.quorum(),2);assert_eq!(s.leader(),None);
        s.record_vote(s.term(),b).unwrap();assert_eq!(s.leader(),Some(a));
    }
    #[test] fn single_node_can_elect_itself() {
        let a=Uuid::new_v4();let mut s=Coordination::new(a,[a]).unwrap();
        s.begin_election(&LogPosition{term:0,index:0}).unwrap();assert_eq!(s.leader(),Some(a));
    }
    #[test] fn rejects_stale_log_and_double_vote() {
        let(mut s,_,b,d)=cluster();s.observe_higher_term(2).unwrap();let local=LogPosition{term:2,index:8};
        assert_eq!(s.request_vote(1,b,&local,&local),Err(ElectionError::StaleTerm));
        assert_eq!(s.request_vote(2,b,&LogPosition{term:1,index:99},&local),Err(ElectionError::StaleLog));
        assert!(s.request_vote(2,b,&local,&local).unwrap());
        assert_eq!(s.request_vote(2,d,&local,&local),Err(ElectionError::AlreadyVoted));
    }
    #[test] fn higher_term_steps_down() {
        let(mut s,_,_,_)=cluster();s.begin_election(&LogPosition{term:0,index:0}).unwrap();
        s.observe_higher_term(9).unwrap();assert_eq!(s.term(),9);assert_eq!(s.leader(),None);
    }
    #[test] fn commits_need_quorum_and_never_regress() {
        let(mut s,a,b,_)=cluster();s.begin_election(&LogPosition{term:0,index:0}).unwrap();s.record_vote(s.term(),b).unwrap();
        assert_eq!(s.advance_commit(4,&[a].into_iter().collect()),Err(ElectionError::InsufficientQuorum));
        s.advance_commit(4,&[a,b].into_iter().collect()).unwrap();
        assert_eq!(s.advance_commit(3,&[a,b].into_iter().collect()),Err(ElectionError::CommitRegression));assert_eq!(s.commit_index(),4);
    }
    #[test] fn restart_restores_hard_state_but_not_leadership_or_election() {
        let(mut original,a,b,_)=cluster();original.begin_election(&LogPosition{term:0,index:0}).unwrap();
        original.record_vote(original.term(),b).unwrap();
        let mut restored=Coordination::restore(a,[a,b],original.term(),original.voted_for(),7).unwrap();
        assert_eq!(restored.term(),1);assert_eq!(restored.voted_for(),Some(a));assert_eq!(restored.commit_index(),7);
        assert_eq!(restored.leader(),None);assert_eq!(restored.record_vote(1,b),Err(ElectionError::NotCandidate));
    }
    #[test] fn restore_rejects_vote_for_unknown_member() {
        let a=Uuid::new_v4();let stranger=Uuid::new_v4();
        assert!(matches!(Coordination::restore(a,[a],4,Some(stranger),0),Err(ElectionError::InvalidHardState)));
    }
}
